from Simulation import Simulation
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import pickle
import matplotlib.colors as mcolors
import time
import scipy.stats as stats
from matplotlib.widgets import Slider
import warnings
warnings.filterwarnings("ignore")

"""
ALL SENSITIVITY ANALYSES
"""

def MSE_results_summed_dt(data):
    """
    Docstring for compare_results_summed
    
    :param data: dictionary with keys = dt, values = dataframe containing the summed biomass per t per species
    """
    dts = list(data.keys())
    dts = [float(x[3:]) for x in dts]
    compare_to = min(dts)
    # compare_to = "0.1"
    data_comp = data[f"dt={compare_to}"]
    diffs = {}
    for dt in dts:
        # if dt != compare_to:
        diff = (data[f"dt={dt}"] - data_comp) ** 2
        diff = diff.sum(axis=1)
        diffs[f"dt={dt}"] = diff
    diffs = pd.DataFrame(diffs)
    return diffs

def MSE_results_dt(data):
    """
    Docstring for compare_results
    
    :param data: dictionary with keys = dt, values = dataframe containing the summed biomass per t per species
    """
    dts = list(data.keys())
    dts = [float(x[3:]) for x in dts]
    compare_to = min(dts)
    data_comp = data[f"dt={compare_to}"]
    diffs = {}

    dim = np.prod(data_comp.values[0][0].shape)
    for dt in dts:
        if dt != compare_to:
            diff = (data[f"dt={dt}"] - data_comp) ** 2
            diff = diff.map(lambda arr: np.sum(arr) / dim)
            diff = diff.sum(axis=1)
            diffs[f"dt={dt}"] = diff
    diffs = pd.DataFrame(diffs)
    return diffs

def MSE_results(data, comp=0):
    """
    Docstring for MSE_results
    
    :param data: dictionary with keys = dt, values = dataframe containing the summed biomass per t per species
    """
    runs = list(data.keys())
    compare_to = runs[comp]
    data_comp = data[compare_to]
    diffs = {}

    dim = np.prod(data_comp.values[0][0].shape)
    num_orgs = len(data_comp.columns)
    for r in runs:
        if r != compare_to:
            diff = (data[r] - data_comp) ** 2
            diff = diff.map(lambda arr: np.sum(arr) / dim)
            diff = diff.sum(axis=1) / num_orgs
            diffs[r] = diff
    diffs = pd.DataFrame(diffs)
    return diffs

def RMSE_results(data, comp=0):
    """
    Docstring for RMSE_results. Calculates the relative MSE. 
    
    :param data: dictionary with keys = dt, values = dataframe containing the summed biomass per t per species
    """
    runs = list(data.keys())
    compare_to = runs[comp]
    data_comp = data[compare_to]
    rel_diffs = {}
    rel = data_comp ** 2
    rel = rel.map(lambda arr: np.sum(arr))

    dim = np.prod(data_comp.values[0][0].shape)
    num_orgs = len(data_comp.columns)
    for r in runs:
        if r != compare_to:
            diff = (data[r] - data_comp) ** 2
            diff = diff.map(lambda arr: np.sum(arr) / dim)
            diff = diff / rel
            diff = diff.sum(axis=1) / num_orgs
            rel_diffs[r] = diff
    rel_diffs = pd.DataFrame(rel_diffs)
    return rel_diffs

def plot_diffs(diff, name, title):
    """
    Plots the differences in concentration. 
    """
    if isinstance(diff, pd.DataFrame):
        for k in diff.keys():
            if 'ax' not in locals():
                ax = diff[k].plot() 
            else:
                diff[k].plot(ax=ax)
    ax.ticklabel_format(style='sci', axis='y', scilimits=(0, 0))
    plt.legend()
    plt.title(title)
    plt.xlabel("Days")
    plt.ylabel(title)
    plt.savefig(f"results/sensitivity_analysis/figures_sa/{name}")
    plt.close()

def plot_diffs_init(diff, name, color=None):
    fig, ax = plt.subplots()
    if isinstance(diff, pd.DataFrame):
        for k in diff.keys():
            diff[k].plot(ax=ax, color=color, alpha=0.6)
    ax.ticklabel_format(style='sci', axis='y', scilimits=(0, 0), fontsize=12)
    plt.xlabel("Days", fontsize=14)
    plt.ylabel("MSE", fontsize=14)
    fig.savefig(f"results/sensitivity_analysis/figures_sa/{name}")
    plt.close()

def plot_RMSE(res, name, title):
    seeds = list(res.keys())

    # compute mean dataframe across seeds
    mean_df = sum(res.values()) / len(res.values())

    # create plot
    fig, ax = plt.subplots(figsize=(8, 5))

    for dt in mean_df.columns:
        ax.plot(mean_df.index, mean_df[dt], label=dt)

    ax.set_xlabel("Days")
    ax.set_ylabel("RMSE")
    plt.title(title)
    ax.ticklabel_format(axis='y', style='sci', scilimits=(0,0))
    ax.legend(title=title)

    plt.tight_layout()
    plt.savefig(f"results/sensitivity_analysis/figures_sa/{name}")
    
def survival(results):
    # results: dataframe containing summed results of 1 run
    orgs = results.columns.to_list()
    survived = []
    for org in orgs:
        summed_org = results[org]
        if summed_org.iloc[-1] > 0.01 * summed_org.iloc[0]:
            survived.append(org)
    return survived 

def create_i_matrix(c, noise=False):
    network = pd.read_csv('data/trophic_network.csv', index_col=0)
    org_names = network.index.to_list()

    preds = np.sum(network, axis=1).values
    preds[preds==0] = 1
    preds = np.multiply(network, 1/preds[:, np.newaxis]) * c

    prey = np.sum(network, axis=0).values
    prey[prey==0] = 1
    prey = np.multiply(network.T, 1/prey[:, np.newaxis]).T * -1

    i_matrix = (preds + prey.T) 

    if noise: 
        rand_matrix = np.random.normal(loc=0, scale=0.1, size=i_matrix.shape)
        rand_matrix[i_matrix == 0] = 0
        i_matrix += rand_matrix
    
    mu = i_matrix.mean().mean()
    return i_matrix.values, org_names, mu

def plot_spatiotemporal(results):
    """
    Makes a spatiotemporal plot of the results. It includes a slider for the time
    steps, so you can scroll through the time. All organism groups are side by side,
    with their own grid.
    :param results: a dataframe of the concentrations at each time step in each grid
    cell.
    """
    # matplotlib.use("TkAgg")
    org_names = results.columns.to_list()
    step_size=1

    orgs_minmax = {org: (np.min([np.min(grid) for grid in results[org]]),
                        np.max([np.max(grid) for grid in results[org]]))
                        for org in org_names}

    fig, axes = plt.subplots(1, len(org_names),
                                figsize=(6 * len(org_names), 5))
    plt.subplots_adjust(bottom=0.2)

    ims = []
    for ax, sp in zip(axes, org_names):
        vmin, vmax = orgs_minmax[sp]
        im = ax.imshow(results[sp][0], cmap="Greens", vmin=vmin, vmax=vmax)
        ax.set_title(f"{sp} at t={0}")
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        ims.append(im)

    ax_slider = plt.axes([0.25, 0.05, 0.5, 0.03])
    time_slider = Slider(ax_slider, 'Time', 0,
                            (len(results) - 1) * step_size,
                            valinit=0, valstep=step_size)

    def update(t):
        t_idx = int(round(t / step_size))
        for im, ax, sp in zip(ims, axes, org_names):
            im.set_data(results[sp][t_idx])
            ax.set_title(f"{sp} at t={round(t, 2)}")
        fig.canvas.draw_idle()

    time_slider.on_changed(update)
    plt.show()

def blend_with_white(color, blend):
    """blend=0 → pure color, blend=1 → white"""
    color = np.array(mcolors.to_rgb(color))
    return color * (1 - blend) + np.ones(3) * blend

def plot_all_diffs(all_diffs, name):
    fig, ax = plt.subplots(figsize=(10, 6))

    base_colors = list(mcolors.TABLEAU_COLORS.values())

    for i, (run_name, df) in enumerate(all_diffs.items()):
        base_color = base_colors[i % len(base_colors)]

        n_lines = df.shape[1]
        blends = np.linspace(0.0, 0.5, n_lines)   # subtle lightening only

        for j, col in enumerate(df.columns):
            color = base_color
            ax.plot(
                df.index,
                df[col],
                color=color,
                linewidth=1.5,
                alpha=0.9,
                label=run_name if j == 0 else None
            )

    ax.set_xlabel("Days")
    ax.set_ylabel("MSE")
    ax.set_title("MSE")
    plt.ticklabel_format(style='sci', axis='y', scilimits=(0,0))
    ax.legend(title="c", loc="best")
    plt.tight_layout()
    plt.savefig(f"results/sensitivity_analysis/figures_sa/{name}.png")
    plt.close()

#region SENSITIVITY ANALYSIS DT 
def runs_analysis_dt(dts=None, num_seeds=10): 
    print("\nANALYSIS TIME STEPS")
    if dts is None:
        dts = [1, 0.5, 0.2, 0.1, 0.01]
    paths = []
    for seed in range(num_seeds):
        for dt in dts:
            sim = Simulation(dim=[20,20], 
                            gram_per_cell=1/8, max_t=int(365/dt), solver="RK4",
                            model="reaction_diffusion", step_size=dt, spread_conc="random",
                            taxis=True, normalize=False, sprinkle_amount=0, save=True, 
                            seed_init=seed)

            res, res_summed, path = sim.run()

            paths.append(path)
    # print(paths)

    with open('results/sensitivity_analysis/paths_sa/sa_dt.pickle', 'wb') as handle:
        pickle.dump(paths, handle, protocol=pickle.HIGHEST_PROTOCOL)

def analyze_dt(file_p):
    print("ANALYZE DT")
    file_p.write("FOLDERS DT\n")

    with open('results/sensitivity_analysis/paths_sa/sa_dt.pickle', 'rb') as handle:
        paths = pickle.load(handle)

    seeds = {}
    for p in paths:
        md = open(p + "/metadata.txt", 'r')
        s = False
        while not s:
            ln = md.readline()
            if ln.startswith("Seed_init"): 
                splt = ln.split()
                seed = splt[1]
                s = True
        seeds[p] = seed
    unique_seeds = np.unique(list(seeds.values()))

    print("finished part 1")

    all_results = {}
    for s in unique_seeds: 
        results = {}
        # results_summed = {}
        dts = []
        for path in paths:
            if seeds[path] == s:
                res = pd.read_pickle(path + "/results.pkl")
                # res_summed = pd.read_pickle(path + "/results_summed.pkl")
                dt = float(res.index.to_list()[1] - res.index.to_list()[0])
                dts.append(dt)
                # res.index = res.index * dt
                ind_integer = [float(i).is_integer() for i in res.index.to_list()]
                res = res.iloc[ind_integer]
                results[f"dt={dt}"] = res
                # res_summed.index = res_summed.index * dt
                # res_summed = res_summed.iloc[ind_integer]
                # results_summed[f"dt={dt}"] = res_summed

                txt = f"dt={dt}, seed={s}: {path}\n"
                file_p.write(txt)
        all_results[s] = results

    print("finished part 2")

    dts = np.array(dts)
    comp = int(np.where(dts == dts.min())[0][0])

    all_rel_diffs = {}
    for s in unique_seeds:
        # diffs = MSE_results(results, comp=comp)
        rel_diffs = RMSE_results(results, comp=comp)
        all_rel_diffs[s] = rel_diffs
    
    with open('results/sensitivity_analysis/results_sa/RMSE_dt.pickle', 'wb') as handle:
        pickle.dump(paths, handle, protocol=pickle.HIGHEST_PROTOCOL)

    plot_RMSE(all_rel_diffs, name="dts_rmse.png", title="RMSE")

#endregion 

#region SENSITIVITY ANALYSIS ADDED SOM 

def runs_analysis_SOM(som=None, num_seeds=10):
    print("\nANALYSIS ADDED SOM")
    if som is None:
        som = [0.1, 0.01, 0.001, 0.0001, 0]
    dt = 1
    paths = []
    for seed in range(num_seeds):
        for s in som:
            sim = Simulation(dim=[20,20], 
                            gram_per_cell=1/8, max_t=int(365/dt), solver="RK4",
                            model="reaction_diffusion", spread_conc="random",
                            taxis=True, normalize=False, sprinkle_amount=s, save=True, 
                            seed_som=seed, seed_init=seed)

            res, res_summed, path = sim.run()

            paths.append(path)

    with open('results/sensitivity_analysis/paths_sa/sa_som.pickle', 'wb') as handle:
        pickle.dump(paths, handle, protocol=pickle.HIGHEST_PROTOCOL)

def analyze_SOM(file_p):
    print("ANALYZE SOM")
    file_p.write("\nFOLDERS SOM\n")

    with open('results/sensitivity_analysis/paths_sa/sa_som.pickle', 'rb') as handle:
        paths = pickle.load(handle)
        
    survived = {}
    for p in paths:
        md = open(p + "/metadata.txt", 'r')
        s = False
        f = False
        a = False
        while not (s and f and a):
            ln = md.readline()
            if ln.startswith("Sprinkled"): 
                sprinkled = ln.split()[2]
                s = True
            elif ln.startswith("Finished running:"):
                finished = ln.split()
                finished = (finished[2] == "True")
                f = True
            elif ln.startswith("Seed_SOM"):
                seed = ln.split()[1]
                a = True
        
        if finished:
            results_summed = pd.read_pickle(p + "/results_summed.pkl")
            surv =  survival(results_summed)
            surv.remove("SOM")
            survived[f"som={sprinkled},seed={seed}"] = surv
        
            txt = f"SOM={sprinkled}, seed={seed}: {p}\n"
            file_p.write(txt)

    seeds = []
    SOMs = []
    for k in survived.keys():
        str = k.split(",")
        seed = str[1].split('=')[1]
        som = str[0].split('=')[1]

        if seed not in seeds:
            seeds.append(seed)
        if som not in SOMs:
            SOMs.append(som)

    df = pd.DataFrame(columns=SOMs, index=seeds)
    for k in survived.keys():
        str = k.split(",")
        seed = str[1].split('=')[1]
        som = str[0].split('=')[1]

        df.loc[seed, som] = len(survived[k])

    df = df.mean(axis=0)
    df.to_csv("results/sensitivity_analysis/results_sa/num_survived_SOM.csv")

    txt = ""
    for s in survived.keys():
        txt += f"{s}\n" \
            f"survived: {len(survived[s])} \n {survived[s]}\n\n"

    with open("results/sensitivity_analysis/results_sa/survived_SOM.txt", "w") as f:
        f.write(txt)
    
#endregion

#region SENSITIVITY ANALYSIS INITIAL CONDITIONS

def runs_analysis_initial(num_random=10):
    init = ["random", "clusters"]

    dt = 1
    paths = []
    for i in range(num_random):
        for j in init:
            sim = Simulation(dim=[20,20], 
                gram_per_cell=1/8, max_t=int(365/dt), solver="RK4",
                model="reaction_diffusion", spread_conc=j,
                taxis=True, normalize=False, save=True, 
                seed_init=i, seed_som=0)

            res, res_summed, path = sim.run()
            
            paths.append(path)

    with open('results/sensitivity_analysis/paths_sa/sa_init.pickle', 'wb') as handle:
        pickle.dump(paths, handle, protocol=pickle.HIGHEST_PROTOCOL)

def analyze_initial(file_p):
    print("ANALYZE INITIAL CONDITIONS")    
    file_p.write("FOLDERS INITIAL CONDITIONS\n")

    with open('results/sensitivity_analysis/paths_sa/sa_init.pickle', 'rb') as handle:
        paths = pickle.load(handle)

    results_clusters = {}
    results_summed_clusters = {}

    results_random = {}
    results_summed_random = {}

    survived = {}

    run = 0
    for p in paths:
        md = open(p + "/metadata.txt", 'r')
        i = False
        f = False
        s = False
        # while not (i and f and s):
        while not (i and f):
            ln = md.readline()
            if ln.startswith("Initialization"): 
                init = ln.split()[1]
                i = True
            elif ln.startswith("Finished running:"):
                finished = ln.split()
                finished = (finished[2] == "True")
                f = True
            # elif ln.startswith("Seed_init"):
            #     seed_init = ln.split()[1]
            #     s=True
        
        if finished: 
            handle = f"Init={init}, run={run}"
            res_summed = pd.read_pickle(p + "/results_summed.pkl")
            res = pd.read_pickle(p + "/results.pkl")
            
            if init == "clusters":
                results_summed_clusters[handle] = res_summed
                results_clusters[handle] = res
            elif init == "random":
                results_summed_random[handle] = res_summed
                results_random[handle] = res

            survived[f"{init}_{run}"] = survival(res_summed)
        
            txt = f"{handle}: {p}\n"
            file_p.write(txt)
        run += 1

    comp = 0
    diffs_clusters = MSE_results(results_clusters, comp=comp)
    diffs_random = MSE_results(results_random, comp=comp)

    plot_diffs_init(diffs_clusters, name="init_clusters.png", color="green")
    plot_diffs_init(diffs_random, name="init_random.png", color="blue")

    results_init = results_clusters | results_random
    diffs = MSE_results(results_init, comp=comp)
    plot_diffs_init(diffs, name="init_both.png")

    diffs_clusters.to_csv("results/sensitivity_analysis/results_sa/MSE_init_clusters.csv")
    diffs_random.to_csv("results/sensitivity_analysis/results_sa/MSE_init_random.csv")

    H_clusters = entropy(results_clusters)
    H_random = entropy(results_random)

    plt.figure()
    for col in H_clusters.columns:
        plt.plot(H_clusters.index, H_clusters[col], color="green", alpha=0.6)
    for col in H_random.columns:
        plt.plot(H_random.index, H_random[col], color="blue", alpha=0.6)

    plt.plot([], [], color="green", label="Clustered")
    plt.plot([], [], color="blue", label="Random")
    plt.legend()
    plt.xlabel("Days")
    plt.ylabel("H")
    plt.title("Entropy")
    plt.savefig("results/sensitivity_analysis/figures_sa/init_entropy.png")

    txt = ""
    for s in survived.keys():
        txt += f"{s} survived: {len(survived[s])} \n {survived[s]}\n"
            
    with open("results/sensitivity_analysis/results_sa/survived_init.txt", "w") as f:
        f.write(txt)

def entropy(data):
    # data has columns of orgs, rows of time, entries are 2d numpy arrays
    # stats.entropy(x.flatten())
    temp = data[list(data.keys())[0]]
    H = pd.DataFrame(columns=data.keys(), index=temp.index)
    for key in data.keys():
        val = data[key]
        h = val.map(df_entropy)
        h = h.mean(axis=1)
        H[key] = h
    return H

def df_entropy(x):
    H = stats.entropy(x.flatten()) / np.log(np.prod(x.shape))
    return H

#endregion

#region SENSITIVITY ANALYSIS INTERACTION MATRIX
def runs_analysis_i_matrix(cs=None):
    print("\nANALYSIS MU AND NOISE IN INTERACTION MATRIX")
    num_random = 10
    if cs is None:
        cs = [0, 0.2, 0.5, 0.8, 0.9, 0.99, 1, 1.1, 1.3, 1.5]

    i_matrices = {}
    for c in cs: 
        i_matrix, org_names, mu = create_i_matrix(c=c, noise=False)
        i_matrices[f"nonoise_c={c}"] = i_matrix
        for s in range(1, num_random):
            np.random.seed(s)
            i_matrix, org_names, mu = create_i_matrix(c=c, noise=True)
            i_matrices[f"noise{s}_c={c}"] = i_matrix

    paths = {}
    for key in i_matrices.keys():
        np.random.seed(0)
        dt = 1
        i_matrix = i_matrices[key]
        sim = Simulation(dim=[20,20], 
            gram_per_cell=1/8, max_t=int(365/dt), solver="RK4",
            model="reaction_diffusion", spread_conc="random",
            taxis=True, normalize=False, save=True, 
            interaction_matrix=i_matrix, organisms=org_names)
        res, res_summed, path = sim.run()
        paths[key] = path

    for k in paths.keys():
        print(f"{k}: {paths[k]}")

    with open('results/sensitivity_analysis/paths_sa/sa_mu_noise.pickle', 'wb') as handle:
        pickle.dump(paths, handle, protocol=pickle.HIGHEST_PROTOCOL)

def analyze_i_matrix(file_p, cs=None):
    print("ANALYZE INTERACTION MATRIX")
    file_p.write("\nFOLDERS MU AND NOISE\n")

    with open('results/sensitivity_analysis/paths_sa/sa_mu_noise.pickle', 'rb') as handle:
        paths = pickle.load(handle)

    if cs is None: 
        cs = [0, 0.2, 0.5, 0.8, 0.9, 0.99, 1, 1.1, 1.3, 1.5]
        
    results = {}
    results_summed = {}
    i = 0
    for p in paths.keys():
        path = paths[p]
        res = pd.read_pickle(path + "/results.pkl")
        res_summed = pd.read_pickle(path + "/results_summed.pkl")

        md = open(path + "/metadata.txt", 'r')
        f = False
        while not f:
            ln = md.readline()
            if ln.startswith("Finished running:"):
                finished = ln.split()
                finished = (finished[2] == "True")
                f = True
        
        if finished:
            results[p] = res
            results_summed[p] = res_summed
            i += 1

    all_runs = {}
    summed_runs = {}
    for c in cs:
        all_runs[f"c={float(c)}"] = {}

    for k in results.keys():
        c = float(k.split("c=")[1])

        if "nonoise" in k:
            summed_runs[f"c={float(c)}"] = results_summed[k]
            n = 0
        
        else: 
            n = int(k[5])
        all_runs[f"c={c}"][f"n={n}"] = results[k]
        txt = f"c={c}, n={n}: {paths[k]}\n"
        file_p.write(txt)

    # no noise:
    txt = ""
    for c in cs:
        if f"c={float(c)}" in summed_runs.keys():
            run = summed_runs[f"c={float(c)}"]
            survived = survival(run)
            mu = (9 * c - 9) / 100
            txt += f"c = {c}\n" \
                f"mu = {mu}\n" \
                f"survived: {len(survived)} \n {survived}\n\n"
            
    with open("results/sensitivity_analysis/results_sa/survived_mus.txt", "w") as f:
        f.write(txt)

    # noise: 
    all_diffs = {}
    for c in cs: 
        diffs = MSE_results(all_runs[f"c={float(c)}"])
        all_diffs[f"c={c}"] = diffs
    
    with open('results/sensitivity_analysis/results_sa/MSE_noise_imatrix.pickle', 'wb') as handle:
        pickle.dump(all_diffs, handle, protocol=pickle.HIGHEST_PROTOCOL)

    all_diffs = pd.read_pickle('results/sensitivity_analysis/results_sa/MSE_noise_imatrix.pickle')
    all_diffs.pop("c=1.5")
    all_diffs.pop("c=1.3")
    plot_all_diffs(all_diffs, name="noise_i_matrix")

    mse = all_diffs
    avg_mse = pd.DataFrame(columns=mse.keys(), index=mse['c=0'].index)
    # sd_mse = pd.DataFrame(columns=mse.keys(), index=mse['c=0'].index)

    for key in mse.keys():
        avg_mse[key] = mse[key].mean(axis=1)
        # sd_mse[key] = mse[key].std(axis=1)
    
    avg_mse.plot()
    plt.xlabel("Days")
    plt.ylabel("MSE")
    plt.title("MSE")
    plt.ticklabel_format(style='sci', axis='y', scilimits=(0,0))
    plt.savefig("results/sensitivity_analysis/figures_sa/avg_mse_noise_imatrix.png")

    mse = pd.read_pickle('results/sensitivity_analysis/results_sa/MSE_noise_imatrix.pickle')
    for key in mse.keys():
        try:
            row = mse[key].iloc[0]
            print(f"runs finished for {key}: {len(row.index)}")
        except IndexError:
            None
    
    # # RMSE: 
    # all_rmse = {}
    # for c in cs: 
    #     rmse = RMSE_results(all_runs[f"c={float(c)}"])
    #     all_rmse[f"c={c}"] = rmse
    
    # with open('results/sensitivity_analysis/results_sa/RMSE_noise_imatrix.pickle', 'wb') as handle:
    #     pickle.dump(all_rmse, handle, protocol=pickle.HIGHEST_PROTOCOL)

    # all_rmse = pd.read_pickle('results/sensitivity_analysis/results_sa/RMSE_noise_imatrix.pickle')
    # all_rmse.pop("c=1.5")
    # plot_all_diffs(all_rmse, name="rmse_noise_i_matrix")

    # rmse = all_rmse
    # avg_rmse = pd.DataFrame(columns=rmse.keys(), index=rmse['c=0'].index)
    # # sd_mse = pd.DataFrame(columns=mse.keys(), index=mse['c=0'].index)

    # for key in rmse.keys():
    #     avg_rmse[key] = rmse[key].mean(axis=1)
    #     # sd_mse[key] = mse[key].std(axis=1)
    
    # avg_rmse.plot()
    # plt.xlabel("Days")
    # plt.ylabel("RMSE")
    # plt.title("RMSE")
    # plt.savefig("results/sensitivity_analysis/figures_sa/avg_rmse_noise_imatrix.png")


def open_MSE_noise_imatrix():
    with open('results/sensitivity_analysis/results_sa/MSE_noise_imatrix.pickle', 'rb') as handle:
        all_diffs = pickle.load(handle)
    return all_diffs

#endregion

#region SENSITIVITY ANALYSIS DEATH RATE --> SOM

def runs_analysis_death_rate_som(num_seeds=10, dr=None): 
    print("\nANALYSIS DEATH RATE --> SOM")
    if dr is None:
        dr = list(range(1, 16))
    dt = 1
    paths = []
    for seed in range(num_seeds):
        for rate in dr:
            sim = Simulation(dim=[20,20], 
                            gram_per_cell=1/8, max_t=int(365/dt), solver="RK4",
                            model="reaction_diffusion", spread_conc="random",
                            taxis=True, normalize=False, save=True, 
                            seed_som=seed, seed_init=seed, death_rate_to_som=rate)

            res, res_summed, path = sim.run()
            paths.append(path)

    with open('results/sensitivity_analysis/paths_sa/sa_death_rate_som.pickle', 'wb') as handle:
        pickle.dump(paths, handle, protocol=pickle.HIGHEST_PROTOCOL)

def analyze_death_rate_som(file_p): 
    print("ANALYZE DEATH RATE --> SOM")
    file_p.write("\nFOLDERS DEATH RATE --> SOM\n")

    with open('results/sensitivity_analysis/paths_sa/sa_death_rate_som.pickle', 'rb') as handle:
        paths = pickle.load(handle)
        
    survived = {}
    num_finished = {}
    for p in paths:
        md = open(p + "/metadata.txt", 'r')
        f = False
        s = False
        d = False
        while not (f and s and d):
            ln = md.readline()
            if ln.startswith("Finished running:"):
                finished = ln.split()
                finished = (finished[2] == "True")
                f = True
            elif ln.startswith("Seed_SOM"):
                seed = ln.split()[1]
                s = True
            elif ln.startswith("Death rate --> SOM"):
                dr = ln.split(":")[1]
                d = True

        if finished:
            results_summed = pd.read_pickle(p + "/results_summed.pkl")
            surv =  survival(results_summed)
            surv.remove("SOM")
            survived[f"dr={dr},seed={seed}"] = surv
            txt = f"dr={dr}, seed={seed}: {p}\n"
            file_p.write(txt)

            if f"dr={dr}" in num_finished:
                num_finished[f"dr={dr}"] += 1
            else:
                num_finished[f"dr={dr}"] = 1

    seeds = []
    drs = []
    for k in survived.keys():
        str = k.split(",")
        seed = str[1].split('=')[1]
        dr = str[0].split('=')[1]

        if seed not in seeds:
            seeds.append(seed)
        if dr not in drs:
            drs.append(dr)

    df = pd.DataFrame(columns=drs, index=seeds)
    for k in survived.keys():
        str = k.split(",")
        seed = str[1].split('=')[1]
        dr = str[0].split('=')[1]

        df.loc[seed, dr] = len(survived[k])

    df = df.mean(axis=0)
    df.to_csv("results/sensitivity_analysis/results_sa/num_survived_death_rate_SOM.csv")

    txt = ""
    for s in survived.keys():
        txt += f"{s}\n" \
            f"survived: {len(survived[s])} \n {survived[s]}\n\n"

    df2 = pd.DataFrame(columns=["Num_finished"], index=drs)
    for k in num_finished.keys():
        str = k.split(",")
        dr = str[0].split('=')[1]
        df2.loc[dr] = num_finished[k]
    
    df2.to_csv("results/sensitivity_analysis/results_sa/num_finished_death_rate_SOM.csv")

    with open("results/sensitivity_analysis/results_sa/survived_SOM.txt", "w") as f:
        f.write(txt)

#endregion

#region SENSITIVITY ANALYSIS DEATH RATE MITES

def runs_analysis_mites(num_seeds=10, dr=None): 
    print("\nANALYSIS DEATH RATE MITES")
    if dr is None:
        dr = [x / 100 for x in range(11)]
    dt = 1
    paths = []
    for seed in range(num_seeds):
        for rate in dr:
            sim = Simulation(dim=[20,20], 
                            gram_per_cell=1/8, max_t=int(365/dt), solver="RK4",
                            model="reaction_diffusion", spread_conc="random",
                            taxis=True, normalize=False, save=True, 
                            seed_som=seed, seed_init=seed, death_rates={"mites_omni": rate})

            res, res_summed, path = sim.run()
            paths.append(path)

    with open('results/sensitivity_analysis/paths_sa/sa_death_rate_mites.pickle', 'wb') as handle:
        pickle.dump(paths, handle, protocol=pickle.HIGHEST_PROTOCOL)

def analyze_mites(file_p): 
    print("ANALYZE DEATH RATE MITES")
    file_p.write("\nFOLDERS DEATH RATE MITES\n")

    with open('results/sensitivity_analysis/paths_sa/sa_death_rate_mites.pickle', 'rb') as handle:
        paths = pickle.load(handle)
        
    survived = {}
    num_finished = {}
    res_summed = {}
    for p in paths:
        md = open(p + "/metadata.txt", 'r')
        f = False
        s = False
        d = False
        while not (f and s and d):
            ln = md.readline()
            if ln.startswith("Finished running:"):
                finished = ln.split()
                finished = (finished[2] == "True")
                f = True
            elif ln.startswith("Seed_SOM"):
                seed = ln.split()[1]
                s = True
            elif ln.startswith("Growth rate mites"):
                dr = - float(ln.split(":")[1].replace("\n", ""))
                d = True

        if finished:
            results_summed = pd.read_pickle(p + "/results_summed.pkl")
            surv =  survival(results_summed)
            surv.remove("SOM")
            survived[f"dr={dr},seed={seed}"] = surv
            txt = f"dr={dr}, seed={seed}: {p}\n"
            file_p.write(txt)
            res_summed[f"dr={dr},seed={seed}"] = results_summed

            if f"dr={dr}" in num_finished:
                num_finished[f"dr={dr}"] += 1
            else:
                num_finished[f"dr={dr}"] = 1

    seeds = []
    drs = []
    for k in survived.keys():
        str = k.split(",")
        seed = str[1].split('=')[1]
        dr = str[0].split('=')[1]

        if seed not in seeds:
            seeds.append(seed)
        if dr not in drs:
            drs.append(dr)

    df = pd.DataFrame(columns=drs, index=seeds)
    for k in survived.keys():
        str = k.split(",")
        seed = str[1].split('=')[1]
        dr = str[0].split('=')[1]

        df.loc[seed, dr] = len(survived[k])

    df = df.mean(axis=0)
    df.to_csv("results/sensitivity_analysis/results_sa/num_survived_death_rate_mites.csv")

    txt = ""
    for s in survived.keys():
        txt += f"{s}\n" \
            f"survived: {len(survived[s])} \n {survived[s]}\n\n"

    df2 = pd.DataFrame(columns=["Num_finished"], index=drs)
    for k in num_finished.keys():
        str = k.split(",")
        dr = str[0].split('=')[1]
        df2.loc[dr] = num_finished[k]
    df2.to_csv("results/sensitivity_analysis/results_sa/num_finished_death_rate_mites.csv")

    runs_per_dr = {}
    for k in res_summed.keys():
        str = k.split(",")
        dr = str[0].split('=')[1]
        if dr in runs_per_dr.keys():
            runs_per_dr[dr].append(res_summed[k])
        else:
            runs_per_dr[dr] = [res_summed[k]]
    
    for key, df_list in runs_per_dr.items():
        # Stack into 3D array: (runs, t, i)
        data = np.stack([df.values for df in df_list])
        
        # Average over runs → shape (t, i)
        mean_data = data.mean(axis=0)
        
        # Convert back to DataFrame for convenience
        mean_df = df_list[0].copy()
        mean_df.iloc[:, :] = mean_data
        
        # Plot
        plt.figure()
        for col in mean_df.columns:
            plt.plot(mean_df.index, mean_df[col], label=col)
        
        plt.title(f"Average plot for {key}")
        plt.xlabel("Time")
        plt.ylabel("Value")
        plt.legend()
        plt.savefig(f"results/sensitivity_analysis/figures_sa/avg_runs_mites/plot_avg_dr={key}.png")

    with open("results/sensitivity_analysis/results_sa/survived_mites.txt", "w") as f:
        f.write(txt)

    

#endregion

start = time.time()
file_p = open('results/sensitivity_analysis/paths_sa/paths.txt', 'w')

# RUN SIMULATIONS
# runs_analysis_dt()
# runs_analysis_SOM()
# runs_analysis_i_matrix()
# runs_analysis_initial(num_random=10)
# runs_analysis_death_rate_som()
# runs_analysis_mites(num_seeds=10)

# ANALYZE SIMULATIONS
# analyze_dt(file_p)
# analyze_SOM(file_p)
# analyze_i_matrix(file_p)
analyze_initial(file_p)
# analyze_death_rate_som(file_p)
# analyze_mites(file_p)


end = time.time()
print("runtime:", end - start)
file_p.close()

