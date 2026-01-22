import Simulation
import numpy as np
import time


# VOORBEREIDING PRESENTATIE

# orgs = ["prey", "predator"]
# interaction_matrix = [[0, -.5],          # effect on prey
#                       [.2, 0]]        # effect on predator
# sim = Simulation(dim=[50,50], organisms=orgs, interaction_matrix=interaction_matrix,
#                  gram_per_cell=1, init_conc="data", max_t=500, solver="RK4",
#                  model="reaction-diffusion", step_size=0.1, spread_conc="random",
#                  taxis=False)

# interaction_matrix = [[0, -1, .3],     # effect on nematodes
#                       [0.1, 0, 0],      # effect on mites
#                       [-0.1, 0, 0]] # effect on SOM
# interaction_matrix = np.array(interaction_matrix) * 10
# interaction_matrix = [list(r) for r in interaction_matrix]
# orgs = ["nematodes_root", "mites_omni", "SOM"]
# sim = Simulation(dim=[50,50], organisms=orgs, interaction_matrix=interaction_matrix,
#                  gram_per_cell=1, init_conc="data", max_t=500, solver="RK4",
#                  model="reaction_diffusion", step_size=0.1, spread_conc="random",
#                  taxis=True)

orgs = ["nematodes_root", "mites_omni", "fungi", "springtails", "SOM"]
interaction_matrix = [[0, -1, 0, 0, .3],     # effect on nematodes
                      [0.1, 0, 0, 0.1, 0],      # effect on mites
                      [0, 0, 0, 0, .4],      # effect on fungi
                      [0, -1, 0.3, 0, 0],      # effect on springtails
                      [-0.1, 0,0,0, 0]] # effect on SOM
interaction_matrix = np.array(interaction_matrix)
interaction_matrix = [list(r) for r in interaction_matrix]
sim = Simulation.Simulation(dim=[50,50], organisms=orgs, interaction_matrix=interaction_matrix,
                 gram_per_cell=1, init_conc="data", max_t=200, solver="RK4",
                 model="reaction_diffusion", step_size=0.1, spread_conc="clusters",
                 taxis=True)

# interaction_matrix = [[0, -1, .3],     # effect on nematodes
#                       [0.1, 0, 0],      # effect on mites
#                       [-0.1, 0, 0]] # effect on SOM
# interaction_matrix = np.array(interaction_matrix) * 10
# interaction_matrix = [list(r) for r in interaction_matrix]
# orgs = ["nematodes_root", "mites_omni", "SOM"]
# sim = Simulation(dim=[5,5], organisms=orgs, interaction_matrix=interaction_matrix,
#                  gram_per_cell=1, init_conc="data", max_t=500, solver="RK4",
#                  model="reaction_diffusion", step_size=0.1, spread_conc="test",
#                  taxis=True)

start = time.time()
res, res_avg, final_t = sim.run()
end = time.time()
print("time:", end - start, "seconds.")