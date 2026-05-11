import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from time import time
from scipy.spatial import ConvexHull, convex_hull_plot_2d
from matplotlib.colors import TABLEAU_COLORS, same_color
import glob
import os
from tqdm import tqdm
import pickle
import sys

# start = time()

path = "results/clustering/res_100x100_365steps_initclusters_seedsom0_seedinit1"
print("deleting old figures now")
files = glob.glob(f"{path}/figures/convex_hulls/*")
for f in files:
    os.remove(f)

start = time()
print("reading pickle file")
cluster_points = pd.read_pickle(f"{path}/results/cluster_points.pkl")
print(f"time needed to read using pd.read_pickle: {time()-start}")


print("start plotting now")
for t in tqdm(cluster_points.index):
    colors = list(TABLEAU_COLORS.values())
    fig, ax = plt.subplots()
    i = 0
    for org in cluster_points.columns:
        color = colors[i]
        clusters = cluster_points.loc[t, org]
        if type(clusters) == dict:
            for c in clusters.keys():
                pts = np.array(clusters[c])
                hull = ConvexHull(pts)
                hull_points = pts[hull.vertices]
                hull_points = np.vstack([hull_points, hull_points[0]])
                ax.fill(hull_points[:, 0], hull_points[:, 1], alpha=0.3, color=color)
                ax.plot(hull_points[:, 0], hull_points[:, 1], color=color, linewidth=1)
        i += 1
    # ax.set_xlim(0, 100)
    # ax.set_ylim(0, 100)
    plt.savefig(f"{path}/figures/convex_hulls/fig_{t}.png")
    plt.close()


# cluster_chars = pd.read_pickle(f"{path}/results/cluster_characteristics.pkl")

# print(cluster_chars.head())

end = time()

print(f"running time: {round(end - start, 2)} seconds")

