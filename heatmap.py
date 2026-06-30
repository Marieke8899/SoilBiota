import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import pickle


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
char_labels = {'area_mode': 'Area', 'num_agents_mode': 'Number of agents', 
               'density_mode': 'Density', 'asp_ratio_mode': 'Aspect ratio', 
               'num_clusters': 'Number of clusters'}

setting_labels = {"clusters": "clustered", "random": "random"}

for C in [0.2, 0.8]:
    for init in ["random", "clusters"]:
        col = -1
        fig, axes = plt.subplots(3, 5, figsize=(20,16))
        plt.subplots_adjust(wspace=0.05, hspace=0.05)
        
        for char in chars:
            col += 1
            row = -1
            for omega in [3, 5, 10]:
                row += 1

                # df_SMAPE = pd.DataFrame(np.zeros((5,5)))
                # for seed1 in range(5):
                #     path1 = f"{start}/res_400x400_365steps_init{init}_seedsom{seed1}_seedinit{10+seed1}_cimatrix{C}/cutoff={omega}.0"
                #     data1 = pd.read_pickle(f"{path1}/results/characteristics.pkl")[char]
                #     for seed2 in range(seed1 + 1, 5):
                #         path2 = f"{start}/res_400x400_365steps_init{init}_seedsom{seed2}_seedinit{10+seed2}_cimatrix{C}/cutoff={omega}.0"
                #         data2 = pd.read_pickle(f"{path2}/results/characteristics.pkl")[char]

                #         error = sMAPE(data1, data2)
                #         error = error.sum() / len(org_names)

                #         df_SMAPE.loc[seed1, seed2] = error
                #         df_SMAPE.loc[seed2, seed1] = error

                # df_SMAPE.to_csv(f"results/plots_heatmap/pairwise_SMAPE_init{init}_C{C}_cutoff{omega}_{char}.csv")

                df_SMAPE = pd.read_csv(f"results/plots_heatmap/pairwise_SMAPE_init{init}_C{C}_cutoff{omega}_{char}.csv", index_col=0)
                ax = axes[row, col]
                ax.imshow(df_SMAPE.astype(float), cmap ="Greens", vmin=0, vmax=20, aspect='auto')
                ax.tick_params(axis='x', which='both', bottom=False, top=False, labelbottom=False)
                ax.tick_params(axis='y', which='both', left=False, right=False, labelleft=False)
                ax.set_xticks(np.arange(-0.5, 5, 1), minor=True)
                ax.set_yticks(np.arange(-0.5, 5, 1), minor=True)
                ax.grid(which="minor")
                for (i, j), z in np.ndenumerate(df_SMAPE.values):
                    ax.text(j, i, '{:0.1f}'.format(z), ha='center', va='center', fontsize=16)
                if col == 0:
                    # ax.set_ylabel(f"C={C}\n{setting_labels[init]}\nω={omega}",fontsize=20,rotation=90,labelpad=40,va='center')
                    ax.set_ylabel(f"ω={omega}",fontsize=20,rotation=90,labelpad=14,va='center')
                if row == 0:
                    ax.set_title(char_labels[char], fontsize=20)
        fig.savefig(f"results/plots_heatmap/heatmap_pairwise_SMAPE_init{init}_C{C}.png", bbox_inches="tight", dpi=200)


# PLOTS SMAPE OVER TIME
def sMAPE_t(x, xhat):
    x = x.astype(float).fillna(0).unstack()
    xhat = xhat.astype(float).fillna(0).unstack()
    
    numerator = np.abs(x - xhat)
    denominator = x + xhat
    val = numerator / (denominator)
    val = (100) * val.fillna(0)
    return val

start = 'results'

org_names = ["bacteria", "fungi", "nematodes_root", "nematodes_bact", "nematodes_fungi", 
             "nematodes_omni", "mites_fungi", "mites_omni", "springtails"]
colors = colors = pd.read_csv("data/colors.csv", index_col=0)['color'].to_dict()

chars = ['num_clusters', 'area_mode', 'num_agents_mode', 'density_mode', 'asp_ratio_mode']
# titles = ['Mode area', 'Mode number of agents', 'Mode density', 'Mode aspect ratio', 'Number of clusters']
char_labels = {'area_mode': 'Area', 'num_agents_mode': 'Number of agents', 
               'density_mode': 'Density', 'asp_ratio_mode': 'Aspect ratio', 
               'num_clusters': 'Number of clusters'}

setting_labels = {"clusters": "clustered", "random": "random"}

for char in chars: 
    fig, axes = plt.subplots(figsize=(20,16))
    for C in [0.2, 0.8]:
        for init in ["random", "clusters"]:
            for omega in [3, 5, 10]:
                errors = {}

                for seed1 in range(5):
                    path1 = f"{start}/res_400x400_365steps_init{init}_seedsom{seed1}_seedinit{10+seed1}_cimatrix{C}/cutoff={omega}.0"
                    data1 = pd.read_pickle(f"{path1}/results/characteristics.pkl")[char]
                    for seed2 in range(seed1 + 1, 5):
                        path2 = f"{start}/res_400x400_365steps_init{init}_seedsom{seed2}_seedinit{10+seed2}_cimatrix{C}/cutoff={omega}.0"
                        data2 = pd.read_pickle(f"{path2}/results/characteristics.pkl")[char]

                        error = sMAPE_t(data1, data2)
                        print(error.shape)
                        error = error.sum(axis=1) / len(org_names)
                        print(error.shape)

                        errors[(seed1, seed2)] = error

                with open(f"results/plots_SMAPE/pairwise_SMAPE_t_init{init}_C{C}_cutoff{omega}_{char}.pickle", 'wb') as handle:
                    pickle.dump(errors, handle, protocol=pickle.HIGHEST_PROTOCOL)

                # df_SMAPE = pd.read_csv(f"results/plots_heatmap/pairwise_SMAPE_init{init}_C{C}_cutoff{omega}_{char}.csv", index_col=0)
                # ax = axes[row, col]
                # ax.imshow(df_SMAPE.astype(float), cmap ="Greens", vmin=0, vmax=20, aspect='auto')
                # ax.tick_params(axis='x', which='both', bottom=False, top=False, labelbottom=False)
                # ax.tick_params(axis='y', which='both', left=False, right=False, labelleft=False)
                # ax.set_xticks(np.arange(-0.5, 5, 1), minor=True)
                # ax.set_yticks(np.arange(-0.5, 5, 1), minor=True)
                # ax.grid(which="minor")
                # for (i, j), z in np.ndenumerate(df_SMAPE.values):
                #     ax.text(j, i, '{:0.1f}'.format(z), ha='center', va='center', fontsize=16)
                # if col == 0:
                #     # ax.set_ylabel(f"C={C}\n{setting_labels[init]}\nω={omega}",fontsize=20,rotation=90,labelpad=40,va='center')
                #     ax.set_ylabel(f"ω={omega}",fontsize=20,rotation=90,labelpad=14,va='center')
                # if row == 0:
                #     ax.set_title(char_labels[char], fontsize=20)
        # fig.savefig(f"results/plots_heatmap/heatmap_pairwise_SMAPE_init{init}_C{C}.png", bbox_inches="tight", dpi=200)