import numpy as np
import pandas as pd 
import sys
import Simulation
from scipy.signal import convolve2d
import skimage.measure as skm
import matplotlib.pyplot as plt
from time import time
from pathlib import Path
import shutil
from itertools import chain
import glob
import scipy.stats as stats
from pointpats import PointPattern
from scipy.spatial.distance import jensenshannon

class Patterning:
    def __init__(self, results, path, plot_clusters=False, plot_distributions=False, plot_conc=False, 
                 plot_characteristics=False, cutoff=3):
        self.path = path
        self.plot_clusters = plot_clusters
        self.plot_conc = plot_conc
        self.plot_distributions = plot_distributions
        self.plot_characteristics = plot_characteristics
        self.cutoff = cutoff
        self.org_names = ["bacteria", "fungi", "nematodes_root", "nematodes_bact", "nematodes_fungi", 
                            "nematodes_omni", "mites_fungi", "mites_omni", "springtails"]
        # self.org_names = ["nematodes_bact"]
        self.results = self.to_agents(results[self.org_names])
        self.epsilon = self.get_epsilon()
        self.make_folders()
        self.dim = results.iloc[0,0].shape
        self.area = np.prod(self.dim)
        self.colors = pd.read_csv("data/colors.csv", index_col=0)['color'].to_dict()
        # self.uniformity = self.check_uniform()
        self.conv = self.convolution()

    def make_folders(self):
        folder = self.path
        # Path(folder).mkdir(parents=True, exist_ok=True)
        Path(folder + "/figures").mkdir(parents=True, exist_ok=True)
        Path(folder + "/results").mkdir(parents=True, exist_ok=True)
        Path(folder + f"/cutoff={self.cutoff}/figures").mkdir(parents=True, exist_ok=True)
        Path(folder + f"/cutoff={self.cutoff}/results").mkdir(parents=True, exist_ok=True)
        # Path(folder + "/figures/convex_hulls").mkdir(parents=True, exist_ok=True)
        if self.plot_distributions:
            files = glob.glob(f"{folder}/cutoff={self.cutoff}/figures/distributions")
            for f in files:
                shutil.rmtree(f)
            Path(folder + f"/cutoff={self.cutoff}/figures/distributions").mkdir(parents=True, exist_ok=True)
            
        if self.plot_clusters:
            files = glob.glob(f"{folder}/cutoff={self.cutoff}/figures/clusters/*")
            for f in files:
                shutil.rmtree(f)
            Path(folder + f"/cutoff={self.cutoff}/figures/clusters").mkdir(parents=True, exist_ok=True)
            for org in self.org_names:
                Path(folder + f"/cutoff={self.cutoff}/figures/clusters/{org}").mkdir(parents=True, exist_ok=True)
            
        if self.plot_conc:
            files = glob.glob(f"{folder}/figures/concentrations/*")
            # for f in files:
            #     shutil.rmtree(f)
            Path(folder + f"/figures/concentrations").mkdir(parents=True, exist_ok=True)
            for org in self.org_names:
                Path(folder + f"/figures/concentrations/{org}").mkdir(parents=True, exist_ok=True)
        
        if self.plot_characteristics:
            Path(folder + f"/cutoff={self.cutoff}/figures/characteristics").mkdir(parents=True, exist_ok=True)

    def get_epsilon(self):
        data = pd.read_csv("data/orgs_per_gram.csv", index_col=0)
        eps = data['disp_range'][self.org_names]
        return dict(eps)

    def check_uniform(self):
        print("checking uniformity")
        start = time()
        pvals = pd.DataFrame(index=self.results.index, columns=self.org_names)
        for org in self.org_names:
            print(f"\t checking uniformity of {org}")
            for t in self.results.index:
                conc = self.results.loc[t, org]
                p = conc.ravel()
                p = p / p.sum()

                # total_conc = conc.sum()
                # conc_pdf = np.ravel(conc) / total_conc
                # conc_cdf = conc_pdf.cumsum()
                # pdf_unif = 1 / np.prod(self.dim)
                # pvals.at[t, org] = round(stats.kstest(conc_pdf, "uniform").pvalue, 5)

                # not uniform when pval < alpha
                conc = conc.ravel()
                expected = np.full_like(conc, conc.mean())
                chi2 = np.sum((conc - expected)**2 / expected)
                df = len(conc) - 1
                p = stats.chi2.sf(chi2, df)
                pvals.at[t, org] = round(p, 5)

                # u = np.ones_like(p) / len(p)
                # js = jensenshannon(p, u)**2
                # pvals.at[t, org] = round(js, 5)

                # u = np.ones_like(p)/len(p)
                # H = np.sqrt(0.5*np.sum((np.sqrt(p)-np.sqrt(u))**2))
                # pvals.at[t, org] = H

                # uniformity = stats.entropy(p) / np.log(len(p))
                # pvals.at[t, org] = uniformity
                
                
        pvals.to_csv(f"{self.path}/results/uniformity.csv")
        print(f"checking uniformity took {round(time() - start, 2)} seconds")
        return pvals

    def to_agents(self, data):
        """
        For each time step and organism, it returns the number of agents in each grid cell. 
        It converts the biomass in each cell to the number of agents. 

        :param data: dataframe containing the results for each t and org, where a value
        is a 2d array in the shape self.dim. 
        """
        orgs_per_gram = pd.read_csv("data/orgs_per_gram.csv", index_col=0).loc[self.org_names]
        max_biomass = orgs_per_gram["max_biomass"]
        n_per_agent = orgs_per_gram["n_per_agent"]
        biom_per_agent = n_per_agent.mul(max_biomass)
        num_agents = data.divide(biom_per_agent, axis=1)
        return num_agents

    def convolution(self):
        conv = pd.DataFrame(index=self.results.index, columns=self.org_names, dtype=object)
        for org in self.org_names:
            for t in self.results.index:
                diameter = int(self.epsilon[org]) * 2 + 1
                kernel = np.ones([diameter, diameter])
                conv.at[t, org] = convolve2d(self.results.loc[t, org], kernel, mode="same", boundary="wrap")
        return conv
    
    def find_clusters(self):
        clusters = pd.DataFrame(index=self.results.index, columns=self.org_names, dtype=object)
        asp_ratios = pd.DataFrame(index=self.results.index, columns=self.org_names, dtype=object)
        for org in self.org_names:
            print(f"\t Starting {org} now!")
            st = time()
            for t in self.results.index:
                lb_big, lb_orig, cl, ar = self.clustering_alg(self.conv.loc[t, org], org)
                clusters.at[t, org] = cl
                asp_ratios.at[t, org] = ar

                if self.plot_clusters:
                    self.plot_cluster(lb_orig, org, t)
            print(f"\t\t Took {round(time() - st, 2)} seconds!")
        return clusters, asp_ratios

    def extend(self, data):
        extended = np.hstack((data, data))
        extended = np.vstack((extended, extended))
        return extended
    
    def convert_back(self, labels, num):
        cl_size = np.zeros(num+1)
        for l in range(1, num + 1):
            cl_size[l] = (labels == l).sum()

        final_labels = np.zeros(self.dim)
        for i in range(self.dim[0]):
            for j in range(self.dim[1]):
                ls = [labels[i,j], labels[i + self.dim[0], j], 
                        labels[i, j + self.dim[1]], labels[i + self.dim[0], j + self.dim[1]]]
                cl_sizes = [cl_size[l] for l in ls]
                final_labels[i,j] = ls[np.argmax(cl_sizes)]
        
        return final_labels

    def clustering_alg(self, data, org):
        """
        Performs the clustering algorithm. 
        First extends the concentrations, then determines which grid cells have 
        concentration >= self.cutoff to create clusters. 
        Then finds the labels corresponding to each cluster, and converts back to original domain. 
        Removes clusters that cover more than 90% of area. 

        param data: all number of agents at one time stamp for one organism group. 
        return final_labels: a dataframe of size self.dim, where each grid cell has a label. 
        return clusters: a dictionary with per label the coordinates of grid cells contained in the cluster. 
        """
        X = (data >= self.cutoff)
        diameter = int(self.epsilon[org]) * 2 + 1
        kernel = np.ones([diameter, diameter])
        X = convolve2d(X, kernel, mode='same', boundary='wrap')
        X[X > 0] = 1
        num_cells = len(X[X > 0])

        def merge(lsts):
            sets = [set(lst) for lst in lsts if lst]
            merged = True
            while merged:
                merged = False
                results = []
                while sets:
                    common, rest = sets[0], sets[1:]
                    sets = []
                    for x in rest:
                        if x.isdisjoint(common):
                            sets.append(x)
                        else:
                            merged = True
                            common |= x
                    results.append(common)
                sets = results
            return sets
        
        def get_coordinates(labels, l, transform=(0,0)):
            locs = np.array(np.where(labels == l))
            locs = [[locs[0][i] + transform[0], locs[1][i] + transform[1]] for i in range(locs.shape[1])]
            return locs
        
        def check_neighbors(coord_top, coord_bottom, shift=False):
            """
            list1 is list of coordinates of cluster on top, list2 is list of coordinates of cluster on bottom. 
            return True if need to be moved to the right. 
            """
            if shift: 
                c_top = coord_bottom[1][coord_bottom[0] == self.dim[1] - 1]
                c_bottom = coord_top[1][coord_top[0] == 0]
                coord_bottom, coord_top = c_top, c_bottom
            elif coord_bottom[0].max() >= self.dim[0]:   
                coord_top = coord_top[1][coord_top[0] == self.dim[1] - 1]
                coord_bottom = coord_bottom[1][coord_bottom[0] == self.dim[1]]
            else:
                coord_top = coord_top[1][coord_top[0] == 0]
                coord_bottom = coord_bottom[1][coord_bottom[0] == self.dim[1]-1]

            bottom_left = coord_bottom[coord_bottom < self.dim[0]]
            move = len(list(set(coord_top) & set(bottom_left))) == 0
            return move

        # check clusters around vertical axes
        labels, num = skm.label(X, connectivity=1, return_num=True)
        clusters_centre = list(range(1, num + 1))
        pairs = []
        right = []
        for x_coord in range(self.dim[0]):
            if labels[x_coord, 0] > 0 and labels[x_coord, self.dim[1] - 1] > 0 and not labels[x_coord, 0] == labels[x_coord, self.dim[1] - 1]:
                pairs.append([labels[x_coord, 0], labels[x_coord, self.dim[1] - 1]])
                right.append(labels[x_coord, self.dim[1] - 1])
        right = np.unique(right)

        new_labels = np.zeros((self.dim[0]*3, self.dim[1]*2))
        if len(pairs) > 0:
            comb_labels = merge(pairs)
            for s in comb_labels:
                for l in s:
                    if l in clusters_centre:
                        clusters_centre.remove(l)

            for s in comb_labels:
                for label in s:
                    if label in right:      # this will be label that is picked
                        # cluster = get_coordinates(labels, label)

                        row,col = np.where(labels == label)
                        new_labels[row + self.dim[0], col] = label
                        for l in s:
                            if l != label:  # change labels that are not label
                                row,col = np.where(labels == l)
                                # cluster = get_coordinates(labels, l, transform=(0, self.dim[1]))
                                new_labels[row + self.dim[0], col + self.dim[1]] = label
                                labels[row,col] = label
                        break
        
        # check clusters around horizontal axes
        pairs = []
        top = []
        bottom = []
        for y_coord in range(self.dim[0]):
            # check orig domain
            if (labels[0, y_coord] > 0 and labels[self.dim[0] - 1, y_coord] > 0 and not labels[0, y_coord] == labels[self.dim[0] - 1, y_coord]):
                pairs.append([labels[0, y_coord], labels[self.dim[0] - 1, y_coord]])    
                top.append(labels[0, y_coord])    
                bottom.append(labels[self.dim[0] - 1, y_coord])
        top = np.unique(top)

        if len(pairs) > 0:
            comb_labels = merge(pairs)
            for s in comb_labels:
                for l in s:
                    if l in clusters_centre:
                        clusters_centre.remove(l)

            for s in comb_labels:
                done=[]
                while len(done) < len(s):
                    for label in s:
                        if label in top:      # this will be label that is picked
                            for l in s:
                                if l != label and l in bottom:  # change labels that are not label
                                    if l in new_labels and label in new_labels:
                                        row_l,col_l = np.where(new_labels == l)
                                        new_labels[row_l,col_l] = 0
                                        new_labels[row_l - self.dim[0],col_l] = label
                                        labels[labels == l] = label
                                    else:
                                        #check if it has neighbors in new_labels, otherwise move to the right
                                        coord_bottom = np.where(labels == l)
                                        coord_top_old = np.where(labels == label)
                                        coord_top_new = np.where(new_labels == label)

                                        # if len(coord_top_old[0]) > 0 or len(coord_top_new[0]) > 0:      # then it can be placed on top
                                        shift = False
                                        if len(coord_top_new[0]) > 0:
                                            move = check_neighbors(coord_top=coord_top_new, coord_bottom=coord_bottom)
                                        else:   # then label not in new_labels --> also add those coordinates to the plot! 
                                            if l not in new_labels: 
                                                move = check_neighbors(coord_top=coord_top_old, coord_bottom=coord_bottom)
                                                row, col = coord_top_old
                                                new_labels[row + self.dim[0], col] = label
                                            else: 
                                                move = check_neighbors(coord_top=coord_top_old, coord_bottom=coord_bottom, shift=True)
                                                row, col = coord_top_old
                                                new_labels[row + self.dim[0] * 2, col] = l
                                                labels[row,col] = l
                                                shift = True
                                        
                                        # cluster = get_coordinates(labels, l, transform=(0, self.dim[1]))
                                        if not shift: 
                                            row,col = coord_bottom
                                            new_labels[row, col + self.dim[1] * move] = label
                                            labels[row,col] = label
                        done.append(label)
                        # break

        # Add clusters that do not need to be merged
        for label in clusters_centre:
            row,col = np.where(labels == label)
            new_labels[row,col] = label

        num_cells_new = len(new_labels[new_labels > 0])
        if num_cells_new != num_cells:
            print("something went wrong!")
        
        if new_labels.max() == 0: 
            new_labels[:self.dim[0], :self.dim[1]] = labels

        new_labels, num = skm.label(new_labels > 0, connectivity=1, return_num=True)

        properties = skm.regionprops(new_labels)
        clusters = {}
        asp_ratios = []
        for l in np.unique(new_labels):
            if l != 0:
                locs = np.array(np.where(new_labels == l))

                # Check whether cluster covers > 90% of area, if so, remove the cluster
                if locs.shape[1] <= 0.9 * self.area: 
                    clusters[int(l)] = [(locs[0][i], locs[1][i]) for i in range(locs.shape[1])]
                    try:
                        lambda1 = properties[int(l-1)].major_axis_length
                        lambda2 = properties[int(l-1)].minor_axis_length
                        if lambda2 == 0:
                            lambda2 = 1
                        asp_ratios.append(lambda1 / lambda2)
                    except ZeroDivisionError:
                        print("help?")
                else:
                    new_labels[new_labels == l] = 0
        
        return new_labels, labels, clusters, asp_ratios
    
    def characterize(self, clusters, asp_ratios):
        arrs = [list(clusters.index), self.org_names]
        ind = pd.MultiIndex.from_product(arrs, names=['t', 'org'])
        cols = ['num_clusters', 'area_cluster', 'num_agents', 'density', 'asp_ratio']
        characteristics = pd.DataFrame(index=ind, columns=cols)
        for org in self.org_names:
            for t in clusters.index:
                cl = clusters.loc[t, org]
                num_clusters = len(cl)
                area_cluster = np.zeros(num_clusters)
                asp_ratio = asp_ratios.loc[t, org]
                density = np.zeros(num_clusters)
                num_agents = np.zeros(num_clusters)
                keys = list(cl.keys())
                for i in range(num_clusters):
                    c = cl[keys[i]]
                    area = len(c)
                    area_cluster[i] = area

                    ag = 0
                    for cell in c:
                        cell = (cell[0] % self.dim[0], cell[1] % self.dim[1])
                        ag += self.results.loc[t, org][cell]
                    num_agents[i] = ag

                    density[i] = ag / area
                
                characteristics.loc[(t,org)] = [num_clusters, area_cluster, num_agents, density, asp_ratio]
        
        def find_mode(data):
            """
            finds the xvalue for the highest value in the distribution function of data
            """
            if len(data) == 1:
                return data[0]
            elif len(np.unique(data)) == 1:
                return data[0]
            kde = stats.gaussian_kde(data, bw_method=0.2)
            x_vals = np.linspace(0, max(data), 500)
            y = kde(x_vals)
            i_max = np.argmax(y)
            return x_vals[i_max]

        # mean
        characteristics['area_mean'] = characteristics['area_cluster'].apply(lambda x: np.mean(x) if len(x) > 0 else None)
        characteristics['num_agents_mean'] = characteristics['num_agents'].apply(lambda x: np.mean(x) if len(x) > 0 else None)
        characteristics['density_mean'] = characteristics['density'].apply(lambda x: np.mean(x) if len(x) > 0 else None)
        characteristics['asp_ratio_mean'] = characteristics['asp_ratio'].apply(lambda x: np.mean(x) if len(x) > 0 else None)

        # mode
        characteristics['area_mode'] = characteristics['area_cluster'].apply(lambda x: find_mode(x) if len(x) > 0 else None)
        characteristics['num_agents_mode'] = characteristics['num_agents'].apply(lambda x: find_mode(x) if len(x) > 0 else None)
        characteristics['density_mode'] = characteristics['density'].apply(lambda x: find_mode(x) if len(x) > 0 else None)
        characteristics['asp_ratio_mode'] = characteristics['asp_ratio'].apply(lambda x: find_mode(x) if len(x) > 0 else None)

        # standard deviation
        characteristics['area_std'] = characteristics['area_cluster'].apply(lambda x: np.std(x) if len(x) > 0 else None)
        characteristics['num_agents_std'] = characteristics['num_agents'].apply(lambda x: np.std(x) if len(x) > 0 else None)
        characteristics['density_std'] = characteristics['density'].apply(lambda x: np.std(x) if len(x) > 0 else None)
        characteristics['asp_ratio_std'] = characteristics['asp_ratio'].apply(lambda x: np.std(x) if len(x) > 0 else None)

        characteristics = characteristics[['num_clusters', 'area_cluster', 'area_mean', 'area_mode', 'area_std', 
                                            'num_agents', 'num_agents_mean', 'num_agents_mode', 'num_agents_std', 
                                            'density', 'density_mean', 'density_mode', 'density_std', 
                                            'asp_ratio', 'asp_ratio_mean', 'asp_ratio_mode', 'asp_ratio_std']]
        
        characteristics.to_csv(f"{self.path}/cutoff={self.cutoff}/results/characteristics.csv")
        characteristics.to_pickle(f"{self.path}/cutoff={self.cutoff}/results/characteristics.pkl")

        if self.plot_distributions:
            self.plot_distr(characteristics)
        return characteristics

    def plot_distr(self, chars):
        summ_chars = pd.DataFrame()

        summ_chars = {}
        summ_chars['num_clusters'] = chars.groupby(level='org')['num_clusters'].apply(list)
        summ_chars['areas'] = chars.groupby(level='org')['area_cluster'].apply(lambda x: list(chain.from_iterable(x)))
        summ_chars['num_agents'] = chars.groupby(level='org')['num_agents'].apply(lambda x: list(chain.from_iterable(x)))
        summ_chars['density'] = chars.groupby(level='org')['density'].apply(lambda x: list(chain.from_iterable(x)))
        summ_chars = pd.DataFrame.from_dict(summ_chars)

        xlabels = {'num_clusters': '# clusters', 
                    'areas': '# grid cells', 
                    'num_agents': '# agents', 
                    'density': '# agents / grid cell'}
        titles = {'num_clusters': 'Number of clusters', 
                    'areas': 'Area', 
                    'num_agents': 'Number of agents', 
                    'density': 'Density'}
        xmaxs = {'num_clusters': chars['num_clusters'].max(), 
                    'areas': self.area, 
                    'num_agents': max(list(chain.from_iterable(chars['num_agents']))), 
                    'density': max(list(chain.from_iterable(chars['density'])))}

        for org in summ_chars.index:
            for col in summ_chars.columns:
                summ = summ_chars.loc[(org, col)]
                if len(np.unique(summ)) > 1:
                    kde = stats.gaussian_kde(summ, bw_method=0.2)
                    xmax = xmaxs[col]
                    x = np.linspace(0, xmax, 500)
                    y = kde(x)
                    plt.plot(x, y, color=self.colors[org])
                    plt.xlim(0, xmax)
                    plt.xlabel(xlabels[col])
                    plt.ylabel("Probability")
                    plt.title(f"{titles[col]} ({org})")
                    plt.savefig(f"{self.path}/cutoff={self.cutoff}/figures/distributions/{col}_{org}.png", bbox_inches='tight')
                    plt.close()

    def plot_concentrations(self):
        for org in self.org_names:
            vmin = 0
            vmax = self.results[org].map(np.max).max()
            for t in self.results.index:
                fig, ax = plt.subplots()
                plt.imshow(self.results.loc[t, org], vmin=vmin, vmax=vmax, cmap="Greens")
                ax.tick_params(axis='x', which='both', bottom=False, top=False, labelbottom=False)
                ax.tick_params(axis='y', which='both', left=False, right=False, labelleft=False)
                plt.title(f"{org}, t={t}")
                plt.savefig(f"{self.path}/figures/concentrations/{org}/{org}_t={t}.png")
                plt.close()

    def plot_cluster(self, labels, org, t):
        if labels.max() > 0:
            fig, ax = plt.subplots()
            plt.imshow(self.results.loc[t, org], cmap="Greens")
            ax.contour(labels > 0, levels=np.arange(0.5, labels.max() + 0.5, 1),
                    colors="black", linewidths=1)
            ax.imshow(labels > 0, cmap="Greys", alpha=0.25)
            ax.tick_params(axis='x', which='both', bottom=False, top=False, labelbottom=False)
            ax.tick_params(axis='y', which='both', left=False, right=False, labelleft=False)
            plt.title(f"{org}, t={t}")
            plt.savefig(f"{self.path}/cutoff={self.cutoff}/figures/clusters/{org}/{org}_t={t}.png")
            plt.close()
    
    def moving_avg(self, data, window): 
        """
        Calculates moving average over the past n steps.

        param data: dataframe with multiple columns and T time steps
        param n: window of moving average

        return: dataframe containing values of moving average per T and col, starting at t = n
        """

        N = data.shape[0]
        moving_avg = pd.DataFrame(index=data.index[0:N-window+1], columns=data.columns)
        for t in range(0, N - window + 1):
            avg = np.sum(data.iloc[t:t + window], axis=0) / window
            moving_avg.iloc[t] = avg
        return moving_avg
    
    def plot_mva(self, window, data, title, ylabel, name, zeros=True):
        fig, ax = plt.subplots()
        data = data.unstack(level=1)
        data_mva = self.moving_avg(data, window)

        for org in data_mva.columns:
            mva = data_mva[org]
            if not zeros: 
                mva[mva == 0] = np.nan
            ax.plot(mva, label=org, color=self.colors[org])
        
        plt.title(title)
        plt.legend(bbox_to_anchor=(1, 1), loc="upper left")
        plt.ylabel(ylabel)
        plt.xlabel("Days")
        save_path = f"{self.path}/cutoff={self.cutoff}/figures/characteristics/{name}_withzeros.png" if zeros \
                        else f"{self.path}/cutoff={self.cutoff}/figures/characteristics/{name}_nozeros.png"

        plt.savefig(save_path, bbox_inches='tight')
        plt.close()

    def plot_characteristics_mva(self, chars):
        window = 7

        cols = ['area_mean', 'area_mode', 'area_std', 
                'num_agents_mean', 'num_agents_mode', 'num_agents_std', 
                'density_mean', 'density_mode', 'density_std']
        titles = ['Mean area', 'Mode area', 'Standard deviation area', 
                  'Mean number of agents', 'Mode number of agents', 'Standard deviation number of agents', 
                  'Mean density', 'Mode density', 'Standard deviation density']
        ylabels = ['Grid cells', 'Grid cells', 'Grid cells', 
                   'Number of agents', 'Number of agents', 'Number of agents',
                   'Density', 'Density', 'Density']
        names = cols

        for i in range(len(cols)):
            for z in [True, False]:
                data = chars[cols[i]]
                self.plot_mva(window=window, data=data, title=titles[i], ylabel=ylabels[i], name=names[i], zeros=z)

    def run(self):
        if self.plot_conc:
            self.plot_concentrations()
        clusters, asp_ratios = self.find_clusters()
        clusters.to_pickle(f"{self.path}/cutoff={self.cutoff}/results/clusters.pkl")
        characteristics = self.characterize(clusters, asp_ratios)
        if self.plot_characteristics: 
            self.plot_characteristics_mva(characteristics)
        # self.results = None
        # self.conv = None

        


start = time()
path = "results/runs_vip/smaller_runs/res_50x50_365steps_initclusters_seedsom0_seedinit10_cimatrix0.8"
res = pd.read_pickle(f"{path}/results.pkl")
p = Patterning(res, path, plot_clusters=True, plot_distributions=True, plot_conc=False, plot_characteristics=True, 
               cutoff=10)
p.run()
print(f"Dim: 50 x 50. \n " +
      f"Finished in {round(time() - start, 2)} seconds!\n")

# p = Patterning(res, path, plot_clusters=True, plot_distributions=True, plot_conc=False, plot_characteristics=True, 
#                cutoff=5)
# p.run()
# print(f"Dim: 50 x 50. \n " +
#       f"Finished in {round(time() - start, 2)} seconds!\n")

# p = Patterning(res, path, plot_clusters=True, plot_distributions=True, plot_conc=False, plot_characteristics=True, 
#                cutoff=10)
# p.run()
# print(f"Dim: 50 x 50. \n " +
#       f"Finished in {round(time() - start, 2)} seconds!\n")
# # uniformity check orig: 62 sec




# start = time()
# path = "results/runs_vip/res_100x100_365steps_initrandom_seedsom0_seedinit1"
# res = pd.read_pickle(f"{path}/results.pkl")
# p = Patterning(res, path, plot_clusters=True, plot_distributions=False, plot_conc=False, plot_characteristics=False, 
#                cutoff=10)
# p.run()
# print(f"Dim: 100 x 100. \n " +
#       f"Finished in {round(time() - start, 2)} seconds!")

# start = time()
# path = "results/runs_vip/res_100x100_365steps_initrandom_seedsom0_seedinit1"
# res = pd.read_pickle(f"{path}/results.pkl")
# p = Patterning(res, path, plot_clusters=True, plot_distributions=True, plot_conc=False, plot_characteristics=True, 
#                cutoff=5)
# p.run()
# print(f"Dim: 100 x 100. \n " +
#       f"Finished in {round(time() - start, 2)} seconds!")

# start = time()
# path = "results/runs_vip/res_100x100_365steps_initrandom_seedsom0_seedinit1"
# res = pd.read_pickle(f"{path}/results.pkl")
# p = Patterning(res, path, plot_clusters=True, plot_distributions=True, plot_conc=False, plot_characteristics=True, 
#                cutoff=10)
# p.run()
# print(f"Dim: 100 x 100. \n " +
#       f"Finished in {round(time() - start, 2)} seconds!")

# TODO: IMPLEMENT CSR SOMETHING --> nothing works ugh
# TODO: TOMORROW: 
#       Maybe some runs with bigger dimensions?




# def create_i_matrix(c, noise=False):
#     network = pd.read_csv('data/trophic_network.csv', index_col=0)
#     org_names = network.index.to_list()

#     preds = np.sum(network, axis=1).values
#     preds[preds==0] = 1
#     preds = np.multiply(network, 1/preds[:, np.newaxis]) * c

#     prey = np.sum(network, axis=0).values
#     prey[prey==0] = 1
#     prey = np.multiply(network.T, 1/prey[:, np.newaxis]).T * -1

#     i_matrix = (preds + prey.T) 

#     if noise: 
#         rand_matrix = np.random.normal(loc=0, scale=0.1, size=i_matrix.shape)
#         rand_matrix[i_matrix == 0] = 0
#         i_matrix += rand_matrix
    
#     mu = i_matrix.mean().mean()
#     return i_matrix.values, org_names, mu

# init = "clusters"
# dim = [100, 100]
# max_t = 100
# i_matrix, org_names, mu = create_i_matrix(0.8)

# sim = Simulation.Simulation(dim=dim, max_t=max_t, save=f"{path}_test",
#                             seed_som=0, seed_init=1, spread_conc=init, 
#                             interaction_matrix=i_matrix)
# results, results_summed, p = sim.run()
