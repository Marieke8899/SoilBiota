import Simulation as Simulation
import numpy as np
import pandas as pd
from scipy.interpolate import RegularGridInterpolator
import math
from time import time
import matplotlib.pyplot as plt
from sklearn.cluster import DBSCAN
from matplotlib.colors import LinearSegmentedColormap
from sklearn.decomposition import PCA
import scipy.stats as stats 
from scipy.spatial import ConvexHull
import os
import glob
from pathlib import Path
import shutil
from pointpats import PointPattern, PoissonPointProcess, as_window
import random

random.seed(0)

class Clusters:
    def __init__(self, path, save_all_figs=False):
        self.path = self.get_path(path)
        self.save_path = f"results/clustering/{self.path}"
        self.results = pd.read_pickle(f"results/runs_vip/{self.path}/results.pkl")
        self.dim = self.get_dim()
        self.org_names = list(self.results.columns)
        self.epsilon = self.get_epsilon()
        self.save_all_figs = save_all_figs
        self.make_folders()

    def get_path(self, path):
        path = path.split("/")[-1]
        return path

    def make_folders(self):
        folder = self.save_path
        Path(folder).mkdir(parents=True, exist_ok=True)
        Path(folder + "/figures").mkdir(parents=True, exist_ok=True)
        Path(folder + "/results").mkdir(parents=True, exist_ok=True)

    def get_dim(self):
        """
        Returns dimension of the data self.results. 
        """
        dim = list(self.results.iloc[0,0].shape)
        return dim

    def get_epsilon(self):
        """
        Returns a list of values of epsilon for DBSCAN, which is the dispersal range. 
        """
        orgs_per_gram = pd.read_csv("data/orgs_per_gram.csv", index_col=0).loc[self.org_names]
        epsilon = orgs_per_gram["disp_range"]
        epsilon.at["SOM"] = 1
        return epsilon        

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
        num_indivs = data.divide(max_biomass, axis=1).map(np.sum)
        num_agents = num_indivs.divide(n_per_agent)
        return num_agents

    def make_point_data(self):
        """
        Makes point data from self.results. 
        For each t and org:
            - calculates the number of points (number of agents)
            - calculates the pdf (data / total concentration)
            - calculates entropy of the pdf
            - if entropy <= 0.95:       (--> close to uniformly distributed)
                - generates point data
            - else:
                - point data = []
        """
        data = self.results
        num_agents = self.to_agents(data)

        point_data = pd.DataFrame(index=data.index, columns=data.columns, dtype=object)
        # entropy = pd.DataFrame(index=data.index, columns=data.columns)
        # chi_squared_pdf = pd.DataFrame(index=data.index, columns=data.columns)
        # chi_squared_points = pd.DataFrame(index=data.index, columns=data.columns)
        # ind_dispersion = pd.DataFrame(index=data.index, columns=data.columns)
        nn_kstest = pd.DataFrame(index=data.index, columns=data.columns)


        for org in data.columns:
            for t in data.index:
                conc = data.loc[t][org]
                total_conc = conc.sum()
                n_points = int(num_agents.loc[t][org]/10)   # TODO: divided by 10 for now because takes too long
                pdf = conc / total_conc

                # H = stats.entropy(pdf.flatten()) / np.log(np.prod(self.dim))
                # entropy.loc[t, org] = H
                #
                # chi = stats.chisquare(f_obs=conc.flatten()).pvalue
                # chi_squared_pdf.loc[t, org] = chi


                # sample_var = np.var(conc)
                # mean = np.mean(conc)
                # ind_d = sample_var / mean
                # ind_dispersion.loc[t, org] = ind_d
                # if H <= 0.95:
                # if ind_d > 0.001:
                prob_flat = pdf.ravel()

                indices = np.random.choice(len(prob_flat), size=n_points, p=prob_flat)
                rows, cols = np.unravel_index(indices, pdf.shape)

                points = np.column_stack((rows, cols))

                points = np.column_stack((
                    cols + np.random.rand(len(cols)),
                    rows + np.random.rand(len(rows))))

                pp = PointPattern(points)
                nn_dist = pp.nnd
                A = np.prod(self.dim)

                def cdf_nn(w):
                    rho = len(points) / A
                    return 1 - np.exp(- rho * np.pi * (w ** 2))

                pvalue = stats.kstest(nn_dist, cdf_nn).pvalue[0]    # if p-value < 0.05 definitely not uniform!
                nn_kstest.loc[t, org] = pvalue
                # chi = stats.chisquare(f_obs=points.flatten()).pvalue
                # chi_squared_points.loc[t, org] = chi

                # else:
                #     samples = []

                if pvalue < 0.05:
                    point_data.loc[t, org] = points
                else:
                    point_data.loc[t, org] = []
        return point_data, nn_kstest
    
    def expand_X(self, X):
        """
        Copies the points in X to the right by (self.dim[0], 0) and above
        by (0, self.dim[1]). 

        :param X: a 2D array containing coordinates of points. 
        :return: a 2D array containing 3x as many points. 
        """
        expanded_X = X

        for i in range(2):
            shift = [0,0]
            shift[i] = self.dim[i]
            temp = X + shift
            expanded_X = np.concatenate((expanded_X, temp))

        shift = self.dim[i]
        temp = X + shift
        expanded_X = np.concatenate((expanded_X, temp))
        
        return expanded_X
    
    def convert_back(self, c, X, min_samples):
        """
        Converts the points data X back. 
        Returns the clusters, where each point that was connected to a cluster gets 
        linked to its biggest cluster. This ensures that each cluster is in its original 
        shape, so if a cluster is on the boundary, the points of the cluster are in 
        the blobby shape. It does not guarantee that each point is within self.dim. 
        It also checks whether clusters are at least size min_samples, deletes if smaller. 

        :param c: cluster labels given by DBSCAN. 
        :param X: point data of expanded data. 
        :param min_samples: minimum cluster size. 
        :returns: 
            - The best labels of the original point data. A 2D array containing the labels. 
            - The clusters as described above, so a dictionary where the keys are the 
            number of the cluster, and the values are the points in the cluster. 
        """

        # calculate num clusters in extended, and number of points per cluster
        n_clusters = c.labels_.max() + 1
        size_clusters = {}
        size_clusters[-1] = 0
        for n in range(n_clusters):
            size = len(np.where(c.labels_ == n)[0])
            size_clusters[n] = size

        def max_cluster_size(lst):
            lst.sort()
            size_c = []
            for i in range(len(lst)):
                c = lst[i]
                size = size_clusters[c]
                size_c.append(size)
            i_max = np.argmax(size_c)
            return lst[i_max]

        # convert points in X_expanded back, combine entries with same coordinates, and put their clusters in a list
        num_points = int(len(c.labels_) / 4)
        label_1 = c.labels_[0:num_points]
        label_2 = c.labels_[num_points: 2 * num_points]
        label_3 = c.labels_[2 * num_points:3 * num_points]
        label_4 = c.labels_[3 * num_points:4 * num_points]

        labels = pd.DataFrame({"label_1": label_1, "label_2": label_2,
                               "label_3": label_3, "label_4": label_4})
        labels['all_labels']= labels.values.tolist()
        labels["best"] = labels["all_labels"].apply(max_cluster_size)
        best = list(labels['best'])

        og_labels = pd.DataFrame({"original": c.labels_, "best": best+best+best+best,
                                  "points": list(X)}, dtype=object)
        temp = list(range(num_points))
        og_labels['n'] = temp + temp + temp + temp
        og_labels = og_labels[og_labels['best'] >= 0]
        og_labels = og_labels[og_labels['original'] == og_labels['best']]
        og_labels = og_labels.drop_duplicates(subset="n", keep="first")
        og_labels = og_labels.groupby(['original'])['points'].apply(list)

        for i in og_labels.index:   # TODO: check with Clara and Doina if this is okay. 
            if len(og_labels.loc[i]) < min_samples:
                og_labels = og_labels.drop(i)

        clusters = og_labels.to_dict()
        
        return np.array(labels["best"]), clusters

    def get_clusters(self, data):
        """
        Makes the clusters using DBSCAN. Per t and org: 
            - expands the point data (X_expanded)
            - calculates clusters on X_expanded
            - convert clusters back

        :param data: original point data. 
        :returns: a dataframe containing per t and org a dictionary of the clusters. 
        """

        # clusters = pd.DataFrame(index=data.index, columns=data.columns, dtype=object)
        points_clusters = pd.DataFrame(index=data.index, columns=data.columns, dtype=object)

        if self.save_all_figs:
            files = glob.glob(f"{self.save_path}/figures/clusters/*")
            for f in files:
                shutil.rmtree(f)

        for org in data.columns:
            print(f"\tStarting {org} now!")
            for t in data.index:
                X = data.iloc[t][org]
                # if type(X) is not float:
                if len(X) > 0:
                    X_expanded = self.expand_X(X)
                    eps = self.epsilon[org]
                    min_samples = 10
                    c = DBSCAN(eps=eps, min_samples=min_samples).fit(X_expanded)
                    if org == "nematodes_omni" and t == 2:
                        print("help")
                    c, points_in_c = self.convert_back(c, X_expanded, min_samples)
                # if t == 90 and org == "mites_fungi":
                #     print("hi!")
                # for k in points_in_c.keys():
                #     l = len(points_in_c[k])
                #     if l < 10:
                #         print("help something's wrong")
                #         c = DBSCAN(eps=eps, min_samples=10).fit(X_expanded)
                #         c, points_in_c = self.convert_back(c, X_expanded)
                # clusters.loc[t, org] = c
                    points_clusters.at[t, org] = points_in_c
                # ind = pd.MultiIndex.from_arrays([X_expanded[:,0], X_expanded[:,1]])
                # s = pd.Series(np.array(all_labels["original"]), index=ind)
                # all_clusters.at[t, org] = s

                    # if t == 90:
                        # print(f"saving clusters for t = 90 for {org}")
                    if self.save_all_figs:
                        self.plot_clusters(c, X, org, f"clusters_{org}_t={t}")
        return points_clusters

    def plot_points(self, samples):
        """
        Plots point data in samples. 
        """
        fig, axes = plt.subplots(1,1, figsize=(10, 5))

        axes.scatter(
            samples[:, 0], 
            samples[:, 1], 
            s=2,
            c="black",
            alpha=0.3
        )
        axes.set_title("Samples")
        axes.set_xlim(samples[:, 0].min(), samples[:, 0].max())
        axes.set_ylim(samples[:, 1].min(), samples[:, 1].max())
        axes.set_xticks([])
        axes.set_yticks([])

        plt.tight_layout()
        plt.show()

    def plot_clusters(self, labels, X, org, name=None):
        """
        Plots the clusters. Plots the point data and gives each point
        a color related to its cluster. The noise points are grey. 
        Saves the plot with name. 
        """

        fig, ax = plt.subplots(figsize=(6, 6))

        noise_mask = labels == -1
        ax.scatter(
            X[noise_mask, 0],
            X[noise_mask, 1],
            c="lightgrey",
            s=3,
            alpha=0.5,
            label="Noise"
        )

        cluster_mask = labels != -1
        scatter = ax.scatter(
            X[cluster_mask, 0],
            X[cluster_mask, 1],
            c=labels[cluster_mask],
            cmap="tab20",
            s=3,
            alpha=1,
            label="Clusters"
        )

        ax.set_title(f"Clusters {org}")
        ax.set_xticks([])
        ax.set_yticks([])

        plt.tight_layout()
        if name is None:
            plt.show()
        else: 
            folder = f"results/clustering/figures/clusters/{org}"
            Path(folder).mkdir(parents=True, exist_ok=True)
            plt.savefig(f"{self.save_path}/figures/clusters/{org}/{name}.png")
            plt.close()

    def count_clusters(self, data):
        """
        Counts the number of clusters per t and org. 
        """
        n_clusters = pd.DataFrame(index=data.index, columns=data.columns)

        for org in data.columns:
            for t in data.index:
                c = data.loc[t, org]
                count = c.max() + 1
                n_clusters.loc[t, org] = count

        n_clusters.to_csv("results/clustering/results/n_clusters.csv")
        return n_clusters
    
    def plot_n_clusters(self, n_clusters):
        """
        Plots the number of clusters per org over time. 
        """
        n_clusters.plot()
        plt.xlabel("Days")
        plt.ylabel("# clusters")
        plt.savefig(f"{self.save_path}/figures/n_clusters.png")
        plt.close()

    def characterize_clusters(self, clusters):
        """
        Calculates and saves data on the clusters:
            - number of clusters
            - number of points per cluster
                - average
            - aspect ratio per cluster
                - mean
                - max
            - density
                - min
                - max
                - mean
            - center of clusters

        :param clusters: dataframe containing per t and org a dictionary of the clusters. 
        :return: res, a dataframe with multi index (time and org), containing data on clusters. 
        """
        index = pd.MultiIndex.from_product([list(clusters.index), list(clusters.columns)], names=('t', 'org'))
        res = pd.DataFrame(index=index, columns=["center", "n", "avg_n", "num_clusters", 
                                                 "aspect_ratio", "max_aspect_ratio", "mean_aspect_ratio", 
                                                 "density", "min_density", "max_density", "mean_density"])
        
        for t in clusters.index:
            for org in clusters.columns: 
                c = clusters.at[t, org]
                centers = []
                ns = []
                pca_ratios = []
                densities = []
                if not pd.isnull(c):
                    for k in c.keys():
                        points = np.array(c[k])
                        center = points.mean(axis=0)
                        center = [center[i] % self.dim[i] for i in range(len(center))]
                        centers.append(center)

                        n = len(points)        
                        ns.append(n)

                        pca_ratio = self.pca(points)
                        pca_ratios.append(pca_ratio)

                        density = self.density(points)
                        densities.append(density)

                    

                if len(ns) > 0:
                    avg_n = np.mean(ns)
                else:
                    avg_n = 0
                num_clusters = len(ns)

                res.loc[(t, org), "center"] = centers
                res.loc[(t, org), "n"] = ns
                res.loc[(t, org), "avg_n"] = avg_n
                res.loc[(t, org), "num_clusters"] = num_clusters
                res.loc[(t, org), "aspect_ratio"] = pca_ratios
                res.loc[(t, org), "density"] = densities
        
        # res["max_aspect_ratio"] = res["aspect_ratio"].apply(lambda x: max(x) if type(x) is not float and len(x) > 0 else 0)
        # res["mean_aspect_ratio"] = res["aspect_ratio"].apply(lambda x: np.mean(x) if type(x) is not float and len(x) > 0 else 0)
        
        res["max_aspect_ratio"] = res["aspect_ratio"].apply(lambda x: max(x) if len(x) > 0 else 0)
        res["mean_aspect_ratio"] = res["aspect_ratio"].apply(lambda x: np.mean(x) if len(x) > 0 else 0)

        res["min_density"] = res["density"].apply(lambda x: min(x) if len(x) > 0 else 0)
        res["max_density"] = res["density"].apply(lambda x: max(x) if len(x) > 0 else 0)
        res["mean_density"] = res["density"].apply(lambda x: np.mean(x) if len(x) > 0 else 0)
        return res
    
    def pca(self, points):
        """
        Performs principle component analysis on the points in points. 

        :param points: A 2d array containing points in a cluster. 
        :returns: aspect ratio (the ratio between lambda_1 and lambda_2)
        """
        pca = PCA(n_components=2) 
        pca.fit(points)

        # eig_vecs = pca.components_
        eig_vals = pca.explained_variance_
        ratio = eig_vals[0] / eig_vals[1]
        return ratio

    def density(self, points):
        """
        Calculates the density of the points in points. 
        Divides the number of points by the area of the convex hull. 

        :param points: A 2d array containing points in a cluster. 
        :returns: the density. 
        """
        ch = ConvexHull(points)
        area = ch.area
        density = points.shape[0] / area
        return density




    # def entropy(self, points):
    #     points = np.floor(points)
    #     unique, counts = np.unique(points, axis=0, return_counts=True)
        
    #     total_points = points.shape[0]
    #     entropy = 0
    #     for count in counts:
    #         p_cell = count / total_points
    #         temp = -p_cell * np.log(p_cell)
    #         entropy += temp
    #     entropy = entropy / np.log(np.prod(self.dim))
    #     return entropy

    # def entropy_all(self, data):
    #     entropy = pd.DataFrame(columns=data.columns, index=data.index)
    #     for org in data.columns:
    #         for t in data.index:
    #             points = data.loc[t, org]
    #             H = self.entropy(points)
    #             entropy.loc[t, org] = H
    #     return entropy

    # def plot_lines(self, data, name):
    #     fig, ax = plt.subplots()

    #     for org in data.loc[0].index:
    #         to_plot = data.loc[(slice(None), org), :]
    #         to_plot = to_plot.reset_index(drop=True)
    #         ax.plot(to_plot["avg_n"], label=org)
        
    #     plt.legend()
    #     if name == "avg_points":
    #         plt.title("Average number of point s per cluster")
    #         plt.ylabel("Number of points")
    #     elif name == "n_clusters":
    #         plt.title("Number of clusters per organism")
    #         plt.ylabel("Clusters")
    #     elif name == "max_aspect_ratio":
    #         plt.title("Maximum aspect ratio")
    #         plt.ylabel("Aspect ratio")
    #     elif name == "avg_aspect_ratio":
    #         plt.title("Average aspect ratio")
    #         plt.ylabel("Aspect ratio")   
    #     plt.xlabel("Days")
    #     plt.savefig(f"{self.save_path}/figures/{name}.png")

    def run(self):
        print("start making points")
        point_data, nn_kstest = self.make_point_data()
        # entropy = self.entropy_all(point_data)

        # nn_kstest.plot()
        # plt.legend()
        # plt.savefig(f"{self.save_path}/figures/nn_kstest.png")
        # plt.close()
        nn_kstest.to_csv(f"{self.save_path}/results/nn_kstest.csv")
        point_data.to_csv(f"{self.save_path}/results/point_data.csv")

        # entropy.plot()
        # plt.legend()
        # plt.savefig(f"{self.save_path}/figures/entropy.png")
        # plt.close()
        # entropy.to_csv(f"{self.save_path}/results/entropy.csv")
        #
        # chi_squared_pdf.plot()
        # plt.legend()
        # plt.savefig(f"{self.save_path}/figures/chi_squared_pdf.png")
        # plt.close()
        # chi_squared_pdf.to_csv(f"{self.save_path}/results/chi_squared_pdf.csv")


        # chi_squared_points.plot()
        # plt.legend()
        # plt.savefig(f"{self.save_path}/figures/chi_squared_points.png")

        # chi_squared_points.to_csv(f"{self.save_path}/results/chi_squared_points.csv")

        # ind_dispersion.plot()
        # plt.legend()
        # plt.savefig(f"{self.save_path}/figures/ind_dispersion.png")
        # plt.close()
        # ind_dispersion.to_csv(f"{self.save_path}/results/ind_dispersion.csv")

        print("start making clusters")
        all_clusters = self.get_clusters(point_data)
        all_clusters.to_pickle(f"{self.save_path}/results/cluster_points.pkl")
        # all_clusters = pd.read_pickle(f"{self.save_path}/results/cluster_points.pkl")

        print("start characterizing clusters")
        char_clusters = self.characterize_clusters(all_clusters)
        char_clusters.to_pickle(f"{self.save_path}/results/cluster_characteristics.pkl")
        char_clusters.to_csv(f"{self.save_path}/results/cluster_characteristics.csv")

        # char_clusters = pd.read_pickle(f"{self.save_path}/results/cluster_characteristics.pkl")

        fig, ax = plt.subplots()

        for org in char_clusters.loc[0].index:
            data = char_clusters.loc[(slice(None), org), :]
            data = data.reset_index(drop=True)
            ax.plot(data["num_clusters"], label=org)
        
        plt.legend()
        plt.title("Number of clusters per organism")
        plt.ylabel("Clusters")
        plt.xlabel("Days")
        plt.savefig(f"{self.save_path}/figures/n_clusters.png")

        fig, ax = plt.subplots()

        for org in char_clusters.loc[0].index:
            data = char_clusters.loc[(slice(None), org), :]
            data = data.reset_index(drop=True)
            ax.plot(data["avg_n"], label=org)
        
        plt.legend()
        plt.title("Average number of point s per cluster")
        plt.ylabel("Number of points")
        plt.xlabel("Days")
        plt.savefig(f"{self.save_path}/figures/avg_points.png")

        fig, ax = plt.subplots()

        for org in char_clusters.loc[0].index:
            data = char_clusters.loc[(slice(None), org), :]
            data = data.reset_index(drop=True)
            ax.plot(data["max_aspect_ratio"], label=org)
        
        plt.legend()
        plt.title("Maximum aspect ratio")
        plt.ylabel("Aspect ratio")
        plt.xlabel("Days")
        plt.savefig(f"{self.save_path}/figures/max_aspect_ratio.png")

        fig, ax = plt.subplots()

        for org in char_clusters.loc[0].index:
            data = char_clusters.loc[(slice(None), org), :]
            data = data.reset_index(drop=True)
            ax.plot(data["mean_aspect_ratio"], label=org)
        
        plt.legend()
        plt.title("Average aspect ratio")
        plt.ylabel("Aspect ratio")
        plt.xlabel("Days")
        plt.savefig(f"{self.save_path}/figures/avg_aspect_ratio.png")

        fig, ax = plt.subplots()

        for org in char_clusters.loc[0].index:
            data = char_clusters.loc[(slice(None), org), :]
            data = data.reset_index(drop=True)
            ax.plot(data["mean_density"], label=org)

        plt.legend()
        plt.title("Average density")
        plt.ylabel("Density")
        plt.xlabel("Days")
        plt.savefig(f"{self.save_path}/figures/avg_density.png")

        fig, ax = plt.subplots()

        for org in char_clusters.loc[0].index:
            data = char_clusters.loc[(slice(None), org), :]
            data = data.reset_index(drop=True)
            ax.plot(data["max_density"], label=org)

        plt.legend()
        plt.title("Maximum Density")
        plt.ylabel("Density")
        plt.xlabel("Days")
        plt.savefig(f"{self.save_path}/figures/max_density.png")


        


    
start = time()
path = "results/runs_vip/res_100x100_365steps_initclusters_seedsom0_seedinit1"
c = Clusters(path)
c.run()

end = time()
print(f"Running time: {round(end - start, 2)} seconds")


# TODO: 
#   - WAT MOETEN EPS EN MIN_SAMPLES ZIJN?
#   - WELKE CHARACTERISTICS NOG MEER?

# max_t = 365
# dim = [100,100]
# seed_som = 0
# seed_init = 1
# spread_conc = "random"
#
# name = (f"results/runs_vip/res_{dim[0]}x{dim[1]}_{max_t}steps_init{spread_conc}"
#         f"_seedsom{seed_som}_seedinit{seed_init}")
#
# sim = Simulation.Simulation(dim=dim, max_t=max_t, save=name,
#                             seed_som=seed_som, seed_init=seed_init, spread_conc=spread_conc)
# sim.run()


