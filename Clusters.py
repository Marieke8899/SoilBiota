import Simulation as Simulation
import numpy as np
import pandas as pd
from scipy.interpolate import RegularGridInterpolator
import math
from time import time
import matplotlib.pyplot as plt
from sklearn.cluster import DBSCAN
from matplotlib.colors import LinearSegmentedColormap


class Clusters:
    def __init__(self, path):
        self.path = path
        self.results = pd.read_pickle(self.path + "/results.pkl")
        self.dim = self.get_dim()
        # self.dim = [100, 100] # TODO: what is dim?

    def get_dim(self):
        dim = list(self.results.iloc[0,0].shape)
        return dim

    def make_point_data(self):
        nx, ny = self.dim
        data = self.results

        point_data = pd.DataFrame(index=data.index, columns=data.columns, dtype=object)

        for org in data.columns:
            for t in data.index:
                conc = data.iloc[t][org]
                total_conc = conc.sum()
                n_points = int(nx * ny * total_conc / 100)    # number of points depends on the concentrations
                pdf = conc / total_conc

                prob_flat = pdf.ravel()

                indices = np.random.choice(len(prob_flat), size=n_points, p=prob_flat)
                rows, cols = np.unravel_index(indices, pdf.shape)

                samples = np.column_stack((rows, cols))
                samples = np.column_stack((
                    cols + np.random.rand(len(cols)),
                    rows + np.random.rand(len(rows))))  
                
                point_data.loc[t, org] = samples
        return point_data
    
    def expand_X(self, X):
        expanded_X = X

        for i in range(2):
            shift = [0,0]
            shift[i] = self.dim[i]
            temp = X + shift
            expanded_X = np.concatenate((expanded_X, temp))
        
        return expanded_X
    
    def convert_back(self, c):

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
        num_points = int(len(c.labels_) / 3)
        label_1 = c.labels_[0:num_points]
        label_2 = c.labels_[num_points: 2 * num_points]
        label_3 = c.labels_[2 * num_points:3 * num_points]
       
        labels = pd.DataFrame({"label_1": label_1, "label_2": label_2, "label_3": label_3})
        labels['all_labels']= labels.values.tolist()
        labels["best"] = labels["all_labels"].apply(max_cluster_size)
        return np.array(labels["best"])

    def get_clusters(self, data):
        clusters = pd.DataFrame(index=data.index, columns=data.columns, dtype=object)

        for org in data.columns:
            for t in data.index:
                X = data.iloc[t][org]
                X_expanded = self.expand_X(X)
                c = DBSCAN(eps=3, min_samples=10).fit(X_expanded)
                if t == 90:
                    print("hi!")
                c = self.convert_back(c)
                clusters.loc[t, org] = c

                
                if t == 90:
                    self.plot_clusters(c, X, org, f"clusters_{org}_t={t}")
        return clusters

    def plot_points(self, samples):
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
            plt.savefig(f"results/clustering/figures/clusters/{name}.png")

    def count_clusters(self, data):
        n_clusters = pd.DataFrame(index=data.index, columns=data.columns)

        for org in data.columns:
            for t in data.index:
                c = data.loc[t, org]
                count = c.labels_.max() + 1
                n_clusters.loc[t, org] = count

        n_clusters.to_csv("results/clustering/results/n_clusters.csv")
        return n_clusters
    
    def plot_n_clusters(self, n_clusters):
        n_clusters.plot()
        plt.xlabel("Days")
        plt.ylabel("# clusters")
        plt.savefig("results/clustering/figures/n_clusters.png")

    def run(self):
        print("start making points")
        point_data = self.make_point_data()
        print("start making clusters")
        clusters = self.get_clusters(point_data)
        print("start counting clusters")
        n_clusters = self.count_clusters(clusters)
        self.plot_n_clusters(n_clusters)

        


    
start = time()
c = Clusters("results/runs_vip/res_100x100_100steps_clusters")
c.run()

end = time()
print(f"Running time: {round(end - start, 2)} seconds")


# TODO: 
#   - WAT MOETEN EPS EN MIN_SAMPLES ZIJN?

# sim = Simulation.Simulation(dim=[100, 100], max_t=100, save="results/runs_vip/res_100x100_100steps_clusters", 
#                             seed_som=0, seed_init=1, spread_conc="clusters") 
# sim.run()


