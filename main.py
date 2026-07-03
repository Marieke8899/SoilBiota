import numpy as np
import pandas as pd
from Simulation import Simulation
# from Patterning import Patterning
from time import time
# import argparse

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

i_matrix, org_names, mu = create_i_matrix(0.8)

max_t = 3
dim = [20,20]
seed_som = 0
init = 'random'
C_matrix = 0.2
seed_init = seed_som + 10
# thresholds = 3

start = time()
i_matrix, org_names, mu = create_i_matrix(C_matrix)
path = 'results/test/20x20_0.2'
sim = Simulation(dim=dim, max_t=max_t, save=path,
                    seed_som=seed_som, seed_init=seed_init, spread_conc=init, 
                    interaction_matrix=i_matrix)
results, _, _ = sim.run()

# parser = argparse.ArgumentParser()
# parser.add_argument('--T', type=int, default=365)
# parser.add_argument('--dim', type=int, nargs=2,  default=[400, 400])
# parser.add_argument('--seed', type=int, default=0)
# parser.add_argument('--init', type=str, default='random')
# parser.add_argument('--C', type=float, default=0.8)
# parser.add_argument('--threshold', type=float, nargs='+', default=[3])
# args = parser.parse_args()



# path = (f"results/res_{dim[0]}x{dim[1]}_{max_t}steps_init{init}"
#         f"_seedsom{seed_som}_seedinit{seed_init}_cimatrix{C_matrix}")

# print(f"For run with dimensions {dim}, initial conditions {init}, C {C_matrix}: ")

# start = time()
# i_matrix, org_names, mu = create_i_matrix(C_matrix)
# sim = Simulation(dim=dim, max_t=max_t, save=path,
#                     seed_som=seed_som, seed_init=seed_init, spread_conc=init, 
#                     interaction_matrix=i_matrix)
# results, _, _ = sim.run()
# print(f"Time simulation: {round(time() - start, 2) / 60} minutes")
# # results = pd.read_pickle(f'{path}/results/results.pkl')

# for T in thresholds: 
#     start = time()
#     p = Patterning(results=results, path=path, plot_clusters=True, plot_distributions=True, 
#                     plot_conc=True, plot_characteristics=True, cutoff=T)
#     p.run()
#     end = time()            
#     print(f"Running time with threshold {T}: {round(end - start, 2)/60} minutes")
