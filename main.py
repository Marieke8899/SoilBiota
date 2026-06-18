import numpy as np
import pandas as pd
from Simulation import Simulation
from Patterning import Patterning
from time import time
import argparse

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

parser = argparse.ArgumentParser()
parser.add_argument('--dim', type=int, nargs=2,  default=[400, 400])
parser.add_argument('--seed', type=int, default=0)
parser.add_argument('--init', type=str, default='random')
parser.add_argument('--C', type=float, default=0.8)
parser.add_argument('--threshold', type=float, nargs='+', default=[3])
args = parser.parse_args()

max_t = 365
dim = args.dim
seed_som = args.seed
init = args.init
C_matrix = args.C
seed_init = seed_som + 10
thresholds = args.threshold


path = (f"results/final_runs/res_{dim[0]}x{dim[1]}_{max_t}steps_init{init}"
        f"_seedsom{seed_som}_seedinit{seed_init}_cimatrix{C_matrix}")

print(f"For run with dimensions {dim}, initial conditions {init}, C {C_matrix}: ")

start = time()
i_matrix, org_names, mu = create_i_matrix(C_matrix)
sim = Simulation(dim=dim, max_t=max_t, save=path,
                    seed_som=seed_som, seed_init=seed_init, spread_conc=init, 
                    interaction_matrix=i_matrix)
results, _, _ = sim.run()
print(f"Time simulation: {round(time() - start, 2) / 60} minutes")

for T in thresholds: 
    start = time()
    p = Patterning(results=results, path=path, plot_clusters=True, plot_distributions=True, 
                    plot_conc=True, plot_characteristics=True, cutoff=T)
    p.run()

    end = time()            
    print(f"Running time with threshold {T}: {round(end - start, 2)/60} minutes")

# max_t = 365
# dim = [400, 400]
# seed_som = [4]
# spread_conc = ["clusters"]
# C_imatrix = [0.8]

# for s_som in seed_som:
#     s_init = s_som + 10
#     for init in spread_conc: 
#         for c in C_imatrix:
#             path = (f"results/final_runs_clustered/res_{dim[0]}x{dim[1]}_{max_t}steps_init{init}"
#                     f"_seedsom{s_som}_seedinit{s_init}_cimatrix{c}")
#             print(path)
#             i_matrix, org_names, mu = create_i_matrix(c)

#             sim = Simulation.Simulation(dim=dim, max_t=max_t, save=False,
#                                         seed_som=s_som, seed_init=s_init, spread_conc=init, 
#                                         interaction_matrix=i_matrix)
#             results, results_summed = sim.run()

#             start = time()
#             c = Clusters.Clusters(path, save_all_figs=True, results=results)
#             c.run()

#             results_summed.to_csv(f"{path}/results/res_summed.csv")

#             end = time()
#             print(f"Running time: {round(end - start, 2)} seconds")

#             print(f"Finished {path}")





# chars = pd.read_pickle("results/clustering/res_100x100_365steps_initrandom_seedsom0_seedinit1/results/cluster_characteristics.pkl")
# for i in chars.index:
#     data = chars.loc[i]
#     n_all = data["cluster_size_all"]
#     n = data["n"]
#     if n_all != n and type(n_all) != float:
#         print(f"cluster size all: \t{n_all}\n" + \
#               f"cluster size: \t\t{n} \n")
        
# max_t = 100
# dim = [50, 50]
# s_som = 0
# s_init = 0
# init = "random"
# c = 0.2

# path = (f"results/test/res_{dim[0]}x{dim[1]}_{max_t}steps_init{init}"
#                     f"_seedsom{s_som}_seedinit{s_init}_cimatrix{c}")
# i_matrix, org_names, mu = create_i_matrix(c)

# sim = Simulation.Simulation(dim=dim, max_t=max_t,
#                             seed_som=s_som, seed_init=s_init, spread_conc=init, 
#                             interaction_matrix=i_matrix, save=False)
# results, result_summed = sim.run()

# start = time()
# c = Clusters.Clusters(path, save_all_figs=True, results=results)
# c.run()

# end = time()
# print(f"Running time: {round(end - start, 2)} seconds")
