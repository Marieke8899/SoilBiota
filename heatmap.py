import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def sMAPE(x, xhat):
    x = x.astype(float).fillna(0).unstack()
    xhat = xhat.astype(float).fillna(0).unstack()
    T = len(x.index)
    numerator = np.abs(x - xhat)
    denominator = x + xhat
    val = numerator / (denominator)
    val = ((100/T) * val.fillna(0)).sum(axis=0)
    return val

# def sMAPE_t(x, xhat, orgs):
#     x = x.astype(float).fillna(0).unstack()[orgs]
#     xhat = xhat.astype(float).fillna(0).unstack()[orgs]
#     n = 7
#     N = len(x.index)
#     mva_x = pd.DataFrame(index=x.index[0:N - n + 1], columns=x.columns)
#     mva_xhat = pd.DataFrame(index=x.index[0:N - n + 1], columns=x.columns)

#     for t in range(0, N - n + 1):
#         avg_x = np.sum(x.iloc[t:t + n], axis=0) / n
#         mva_x.iloc[t] = avg_x

#         avg_xhat = np.sum(xhat.iloc[t:t + n], axis=0) / n
#         mva_xhat.iloc[t] = avg_xhat

#     T = len(x.index)
#     numerator = np.abs(mva_x - mva_xhat)
#     denominator = mva_x + mva_xhat
#     val = numerator.astype(float) / (denominator.astype(float))
#     val = 100 * val.fillna(0)
#     return val

# PLOTS SMAPE HEATMAP
start = 'results'

org_names = ["bacteria", "fungi", "nematodes_root", "nematodes_bact", "nematodes_fungi", 
             "nematodes_omni", "mites_fungi", "mites_omni", "springtails"]
colors = colors = pd.read_csv("data/colors.csv", index_col=0)['color'].to_dict()

chars = ['num_clusters', 'area_mode', 'num_agents_mode', 'density_mode', 'asp_ratio_mode']
# titles = ['Mode area', 'Mode number of agents', 'Mode density', 'Mode aspect ratio', 'Number of clusters']
char_labels = {'area_mode': '# grid cells', 'num_agents_mode': '# agents', 
               'density_mode': '# agents / # grid cells', 'asp_ratio_mode': 'aspect ratio', 
               'num_clusters': '# clusters'}

# setting_labels = {"clusters": "clustered", "random": "random"}
# fig, axes = plt.subplots(12, 5, figsize=(40, 14))
# plt.subplots_adjust(wspace=0.05, hspace=0.05)
# col = -1
# for char in chars:
#     col += 1
#     row = -1
#     for C in [0.2, 0.8]:
#         for init in ["random", "clusters"]:
#             for omega in [3, 5, 10]:
#                 row += 1

#                 # df_SMAPE = pd.DataFrame(np.zeros((5,5)))
#                 # for seed1 in range(5):
#                 #     path1 = f"{start}/res_400x400_365steps_init{init}_seedsom{seed1}_seedinit{10+seed1}_cimatrix{C}/cutoff={omega}.0"
#                 #     data1 = pd.read_pickle(f"{path1}/results/characteristics.pkl")[char]
#                 #     for seed2 in range(seed1 + 1, 5):
#                 #         path2 = f"{start}/res_400x400_365steps_init{init}_seedsom{seed2}_seedinit{10+seed2}_cimatrix{C}/cutoff={omega}.0"
#                 #         data2 = pd.read_pickle(f"{path2}/results/characteristics.pkl")[char]

#                 #         error = sMAPE(data1, data2)
#                 #         error = error.sum() / len(org_names)

#                 #         df_SMAPE.loc[seed1, seed2] = error
#                 #         df_SMAPE.loc[seed2, seed1] = error

#                 # df_SMAPE.to_csv(f"results/plots_heatmap/pairwise_SMAPE_init{init}_C{C}_cutoff{omega}_{char}.csv")

#                 df_SMAPE = pd.read_csv(f"results/plots_heatmap/pairwise_SMAPE_init{init}_C{C}_cutoff{omega}_{char}.csv", index_col=0)
#                 ax = axes[row, col]
#                 ax.imshow(df_SMAPE.astype(float), cmap ="Greens", vmin=0, vmax=100, aspect='auto')
#                 ax.tick_params(axis='x', which='both', bottom=False, top=False, labelbottom=False)
#                 ax.tick_params(axis='y', which='both', left=False, right=False, labelleft=False)
#                 ax.set_xticks(np.arange(-0.5, 5, 1), minor=True)
#                 ax.set_yticks(np.arange(-0.5, 5, 1), minor=True)
#                 ax.grid(which="minor")
#                 for (i, j), z in np.ndenumerate(df_SMAPE.values):
#                     ax.text(j, i, '{:0.1f}'.format(z), ha='center', va='center', fontsize=13)
#                 if col == 0:
#                     ax.set_ylabel(f"C={C}\n{setting_labels[init]}\nω={omega}",fontsize=20,rotation=90,labelpad=40,va='center')
#                 if row == 0:
#                     ax.set_title(char_labels[char], fontsize=20)
# fig.savefig(f"results/plots_heatmap/heatmap_pairwise_SMAPE.png", bbox_inches="tight", dpi=200)

import matplotlib.gridspec as gridspec

setting_labels = {"clusters": "clustered", "random": "random"}
settings = [(C, init) for C in [0.2, 0.8] for init in ["random", "clusters"]]  # 4 groups
omegas = [3, 5, 10]

n_cols = 5
n_groups = len(settings)       # 4
rows_per_group = len(omegas)   # 3

# build height ratios: 3 normal rows + 1 thin spacer row, repeated, no spacer after last group
height_ratios = []
for g in range(n_groups):
    height_ratios += [1, 1, 1]
    if g != n_groups - 1:
        height_ratios.append(0.4)  # spacer row height, tweak as needed

n_total_rows = len(height_ratios)

fig = plt.figure(figsize=(40, 14))
gs = gridspec.GridSpec(n_total_rows, n_cols, height_ratios=height_ratios,
                        wspace=0.05, hspace=0.05)

axes = np.empty((n_groups, rows_per_group, n_cols), dtype=object)

for col, char in enumerate(chars):
    grid_row = 0  # tracks position including spacers
    for g, (C, init) in enumerate(settings):
        group_axes_rows = []
        for r, omega in enumerate(omegas):
            df_SMAPE = pd.read_csv(
                f"results/plots_heatmap/pairwise_SMAPE_init{init}_C{C}_cutoff{omega}_{char}.csv",
                index_col=0
            )
            ax = fig.add_subplot(gs[grid_row, col])
            axes[g, r, col] = ax
            ax.imshow(df_SMAPE.astype(float), cmap="Greens", vmin=0, vmax=100, aspect='auto')
            ax.tick_params(axis='x', which='both', bottom=False, top=False, labelbottom=False)
            ax.tick_params(axis='y', which='both', left=False, right=False, labelleft=False)
            ax.set_xticks(np.arange(-0.5, 5, 1), minor=True)
            ax.set_yticks(np.arange(-0.5, 5, 1), minor=True)
            ax.grid(which="minor")
            for (i, j), z in np.ndenumerate(df_SMAPE.values):
                ax.text(j, i, '{:0.1f}'.format(z), ha='center', va='center', fontsize=13)

            if col == 0:
                # small omega label, close to the axis
                ax.set_ylabel(f"ω={omega}", fontsize=16, rotation=90, labelpad=10, va='center')
            if g == 0 and r == 0:
                ax.set_title(char_labels[char], fontsize=20)

            group_axes_rows.append(ax)
            grid_row += 1

        if col == 0:
            # one combined label per group, centered across its 3 axes, placed further left
            top_y = group_axes_rows[0].get_position().y1
            bottom_y = group_axes_rows[-1].get_position().y0
            mid_y = (top_y + bottom_y) / 2
            fig.text(-0.03, mid_y, f"C={C}\n{setting_labels[init]}",
                     fontsize=20, rotation=90, ha='center', va='center',
                     transform=fig.transFigure)

        if g != n_groups - 1:
            grid_row += 1  # skip the spacer row

fig.savefig("results/plots_heatmap/heatmap_pairwise_SMAPE.png", bbox_inches="tight", dpi=200)