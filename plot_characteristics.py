import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def moving_avg(data, window): 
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

def plot_mva(window, data, title, ylabel, name, path, zeros=True):
    fig, ax = plt.subplots()
    colors = pd.read_csv("data/colors.csv", index_col=0)['color'].to_dict()
    data = data.unstack(level=1)
    data_mva = moving_avg(data, window)

    for org in data_mva.columns:
        mva = data_mva[org]
        if not zeros: 
            mva[mva == 0] = np.nan
        ax.plot(mva, label=org, color=colors[org])
    
    plt.title(title)
    plt.legend(bbox_to_anchor=(1, 1), loc="upper left")
    plt.ylabel(ylabel)
    plt.xlabel("Days")
    save_path = f"{path}/figures/characteristics/{name}_withzeros.png" if zeros \
                    else f"{path}/figures/characteristics/{name}_nozeros_window={window}.png"

    plt.savefig(save_path, bbox_inches='tight')
    plt.close()

def plot_characteristics_mva(chars, path):
    window = 1

    cols = ['area_mode', 'num_agents_mode', 'density_mode', 'asp_ratio_mode']
    titles = ['Mode area', 'Mode number of agents', 'Mode density', 'Mode aspect ratio']
    ylabels = ['Grid cells', 'Number of agents', '# agents / grid cell', 'λ1/λ2']
    names = cols

    for i in range(len(cols)):
        for z in [True, False]:
            data = chars[cols[i]]
            plot_mva(window=window, data=data, title=titles[i], ylabel=ylabels[i], name=names[i], path=path, zeros=z)


for cutoff in [3,5,10]:
    path = f"results/runs_vip/res_400x400_100steps_initclusters_seedsom0_seedinit1/cutoff={cutoff}"
    chars = pd.read_pickle(f"{path}/results/characteristics.pkl")
    plot_characteristics_mva(chars, path)



