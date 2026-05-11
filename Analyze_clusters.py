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
from matplotlib.patches import Patch

def plot_convex_hulls(cluster_points):
    print("start plotting now")
    colors = list(TABLEAU_COLORS.values())
    colors = {
        org: colors[i]
        for i, org in enumerate(cluster_points.columns)}
    legend_handles = [Patch(facecolor=color, edgecolor=color, alpha=1, label=species)
            for species, color in colors.items()]
    
    for t in tqdm(cluster_points.index):
        fig, ax = plt.subplots()
        i = 0
        for org in cluster_points.columns:
            color = colors[org]
            clusters = cluster_points.loc[t, org]
            # added_label = False
            if type(clusters) == dict:
                for c in clusters.keys():
                    # label = org if not added_label else None
                    # added_label = True
                    points = np.array(clusters[c])
                    points = check_boundary(points)
                    for pts in points.values(): 
                        hull = ConvexHull(pts)
                        hull_points = pts[hull.vertices]
                        hull_points = np.vstack([hull_points, hull_points[0]])
                        ax.fill(hull_points[:, 0], hull_points[:, 1], alpha=0.4, color=color)
                        ax.plot(hull_points[:, 0], hull_points[:, 1], color=color, linewidth=1)
                        centroid = hull_points.mean(axis=0)
                        # ax.text(centroid[0],centroid[1],str(c),ha='center',va='center',fontsize=10,weight='bold')

            i += 1
        ax.legend(handles=legend_handles, bbox_to_anchor=(1, 1), loc="upper left")
        ax.set_xlim(0, 100)
        ax.set_ylim(0, 100)
        plt.title(f"t = {t}")
        # plt.legend()
        plt.savefig(f"{path}/figures/convex_hulls/fig_{t}.png", bbox_inches='tight')
        plt.close()

def check_boundary(points):
    """
    param points: the points in a cluster. 

    returns: a dictionary with the points per quartile. 
    """
    pts_quartile = {}
    # if np.all(points[:, 0] > 100) and np.all(points[:, 1] > 100): 
    #     points = points - [100, 100]
    
    pts_quartile[0] = points
    pts_quartile[1] = points - [100, 0]
    pts_quartile[2] = points - [0, 100]
    pts_quartile[3] = points - [100, 100]

    delete = []
    for k, pts in pts_quartile.items():
        x_pts = pts[:, 0]
        y_pts = pts[:, 1] 

        if np.all(x_pts > 100) or np.all(x_pts < 0) or np.all(y_pts > 100) or np.all(y_pts < 0):
            delete.append(k)

    for d in delete:
        pts_quartile.pop(d)

    return pts_quartile
    



            


def del_old_files(path):
    print("deleting old figures now")
    files = glob.glob(f"{path}/figures/convex_hulls/*")
    for f in files:
        os.remove(f)

# cluster_chars = pd.read_pickle(f"{path}/results/cluster_characteristics.pkl")

# print(cluster_chars.head())

# start = time()

print("CLUSTERED INITIALIZATION")
path = "results/clustering/res_100x100_365steps_initclusters_seedsom0_seedinit1"

start = time()
print("reading pickle file")
cluster_points = pd.read_pickle(f"{path}/results/cluster_points.pkl")
print(f"time needed to read using pd.read_pickle: {time()-start}")

del_old_files(path)
plot_convex_hulls(cluster_points)

end = time()
print(f"running time: {round(end - start, 2)} seconds")


print("RANDOM INITIALIZATION")
path = "results/clustering/res_100x100_365steps_initrandom_seedsom0_seedinit1"

start = time()
print("reading pickle file")
cluster_points = pd.read_pickle(f"{path}/results/cluster_points.pkl")
print(f"time needed to read using pd.read_pickle: {time()-start}")

del_old_files(path)
plot_convex_hulls(cluster_points)

end = time()

print(f"running time: {round(end - start, 2)} seconds")

