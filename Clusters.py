import Simulation as Simulation
import numpy as np
import pandas as pd
from lintsampler import LintSampler
from scipy.interpolate import RegularGridInterpolator
import math
from time import time
import matplotlib.pyplot as plt
from sklearn.cluster import DBSCAN
from matplotlib.colors import LinearSegmentedColormap


class Clusters:
    def __init__(self, path):
        self.path = path
        self.dim = [100, 100] # TODO: what is dim?

    def make_point_data(self, data):
        nx, ny = self.dim
        N = int(nx * ny) # TODO: THE AMOUNT OF POINTS PROBABLY DEPENDS ON THE CONCENTRATION BEFORE NORMALIZING?

        point_data = pd.DataFrame(index=data.index, columns=data.columns, dtype=object)

        for org in data.columns:
            for t in data.index:
                pdf = data.iloc[t][org]
                pdf = pdf / pdf.sum()

                prob_flat = pdf.ravel()

                indices = np.random.choice(len(prob_flat), size=N, p=prob_flat)
                rows, cols = np.unravel_index(indices, pdf.shape)

                samples = np.column_stack((rows, cols))
                samples = np.column_stack((
                    cols + np.random.rand(len(cols)),  # x ∈ [col, col+1)
                    rows + np.random.rand(len(rows))))  
                
                point_data.loc[t, org] = samples
        return point_data

    def get_clusters(self, data):
        clusters = pd.DataFrame(index=data.index, columns=data.columns, dtype=object)

        for org in data.columns:
            for t in data.index:
                X = data.iloc[t][org]
                c = DBSCAN(eps=3, min_samples=10).fit(X)
                clusters.loc[t, org] = c
        return clusters

    def plot_points(self, samples):
        fig, axes = plt.subplots(1,1, figsize=(10, 5))

        # --- Right: sampled points ---
        axes.scatter(
            samples[:, 0],   # x
            samples[:, 1],   # y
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

    def plot_clusters(self, clusters, X):
        labels = clusters.labels_
        fig, ax = plt.subplots(figsize=(6, 6))

        # --- Noise points (label = -1) ---
        noise_mask = labels == -1
        ax.scatter(
            X[noise_mask, 0],
            X[noise_mask, 1],
            c="lightgrey",
            s=3,
            alpha=0.5,
            label="Noise"
        )

        # --- Clustered points ---
        cluster_mask = labels != -1
        scatter = ax.scatter(
            X[cluster_mask, 0],
            X[cluster_mask, 1],
            c=labels[cluster_mask],
            cmap="tab10",
            s=3,
            alpha=0.7,
            label="Clusters"
        )

        ax.set_title("Clustered Samples")
        ax.set_xticks([])
        ax.set_yticks([])

        plt.tight_layout()
        plt.show()

    def count_clusters(self, data):
        n_clusters = pd.DataFrame(index=data.index, columns=data.columns)

        for org in data.columns:
            for t in data.index:
                c = data.loc[t, org]
                count = c.labels_.max()
                n_clusters.loc[t, org] = count

        return n_clusters

    def run(self):
        results = pd.read_pickle(self.path + "/results.pkl")
        point_data = self.make_point_data(results)
        clusters = self.get_clusters(point_data)
        n_clusters = self.count_clusters(clusters)
        n_clusters.to_csv("results/clustering/n_clusters.csv")
        print(n_clusters)
        


    
start = time()

# c = Clusters("results/runs_vip/res_100x100_100steps_clusters")
# c.run()

n_clusters = pd.read_csv("results/clustering/n_clusters.csv", index_col=0)
n_clusters.plot()
plt.show()

end = time()
print(f"Running time: {round(end - start, 2)} seconds")


# TODO: MORGEN! 
#   - AANTAL PUNTEN AF LATEN HANGEN VAN CONCENTRATIE
#   - BOUNDARY CONDITIONS MEENEMEN
#   - WAT MOETEN EPS EN MIN_SAMPLES ZIJN?

# sim = Simulation.Simulation(dim=[100, 100], max_t=100, save="results/runs_vip/res_100x100_100steps_clusters", 
#                             seed_som=0, seed_init=1, spread_conc="clusters") 
# sim.run()


