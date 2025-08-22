import itertools
import time
import Grid
import Organism
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression


class Simulation:
    def __init__(self, dim, organisms, gram_per_cell, interaction_matrix=None,
                 init_conc="data", step_size=1/10, max_t=1000, model="simple_dispersion",
                 solver="forward_euler"):
        self.org_names = organisms
        self.organisms = self.init_organisms()
        self.dim = dim
        self.n_dim = len(dim)
        self.grid = Grid.Grid(dim=self.dim, organisms=organisms,
                              gram_per_cell=gram_per_cell, method_init_conc=init_conc)
        self.interaction_matrix = self.init_interaction_matrix(interaction_matrix)
        self.dispersal_rates = self.get_dispersal_rates()
        self.directions = self.init_directions()
        self.model = model
        self.solver = solver
        self.t = 0
        self.step_size = step_size
        self.max_t = max_t

    def init_interaction_matrix(self, interaction_matrix):
        n = len(self.org_names)
        if type(interaction_matrix) == list:
            temp = interaction_matrix
        elif interaction_matrix == "random":
            temp = np.random.uniform(low=-1, high=1, size=[n, n])
        elif interaction_matrix == "data":
            temp = self.create_interaction_matrix(self.org_names)
        else:
            temp = np.ones([n, n])
        matrix = pd.DataFrame(data=temp, index=self.org_names, columns=self.org_names)
        return matrix

    def create_interaction_matrix(self):
        data = pd.read_csv("data/ASV.abundance_data.csv", index_col=0).T
        data = data[self.org_names]
        interaction_matrix = pd.DataFrame(index=self.org_names, columns=self.org_names)
        for org in self.organisms:
            growth_rate = org.get_growth_rate()
            print(org.name, ": ", growth_rate)
            U = data.values
            b = -growth_rate * np.ones(len(data))
            model = LinearRegression(fit_intercept=False)
            model.fit(U, b)
            interaction_matrix.loc[org.name] = model.coef_
        return interaction_matrix

    def init_organisms(self):
        orgs = []
        data = pd.read_csv("data/orgs_per_gram.csv", index_col=0)
        for org in self.org_names:
            dispersal_rate = data.loc[org]["disp_rate"]
            birth_rate = data.loc[org]["birth_rate"]
            death_rate = data.loc[org]["death_rate"]
            temp = Organism.Organism(name=org, dispersal_rate=dispersal_rate,
                                     birth_rate=birth_rate, death_rate=death_rate)
            orgs.append(temp)
        return orgs

    def init_directions(self):
        directions = list(itertools.product([0, 1, -1], repeat=self.n_dim))
        directions.remove((0,) * self.n_dim)
        return directions

    def get_dispersal_rates(self):
        disp_rates = []
        for g in self.organisms:
            disp_rates.append(g.dispersal_rate)
        return disp_rates

    def update(self):
        start = time.time()

        u_old = self.grid.get_all_concentrations()  # shape: (n_species, n_x, n_y)
        b = np.array([i.birth_rate - i.death_rate for i in self.organisms])
        A = np.array(self.interaction_matrix)

        fu = self.pde(u_old, b, A)
        if self.solver == "forward_euler":
            u_new = self.forward_euler(u_old, fu)
        elif self.solver == "RK4":
            raise NotImplementedError("RK4 not implemented for the whole grid yet.")

        self.grid.set_all_concentrations(u_new)
        duration = time.time() - start
        self.t += 1

    def pde(self, u, b, A):
        temp = b[:, None, None] + np.tensordot(A, u, axes=([1], [0]))
        du = u * temp
        if self.model == "simple_dispersion":
            dispersal = np.zeros_like(u)
            for axis in range(1, u.ndim):
                dispersal_rates = np.array(self.dispersal_rates)
                dispersal += dispersal_rates[:, None, None] * (
                        np.roll(u, 1, axis=axis) + np.roll(u, -1,
                                                           axis=axis) - 2 * u
                )
            du += dispersal
        return du

    def forward_euler(self, u_old, fu):
        u_new = u_old + self.step_size * fu
        return u_new

    def RK4(self, loc, grid_old):
        cell = grid_old.grid[loc]
        u_old = cell.get_all_concentrations()
        b = [i.birth_rate - i.death_rate for i in self.organisms]
        A = self.interaction_matrix
        k1 = self.step_size * self.pde(u_old, b, A, loc, grid_old)
        k2 = self.step_size * self.pde(u_old, b, A, loc, grid_old, (1 / 2) * k1)
        k3 = self.step_size * self.pde(u_old, b, A, loc, grid_old, (1 / 2) * k2)
        k4 = self.step_size * self.pde(u_old, b, A, loc, grid_old, k3)
        u_new = u_old + (1 / 6) * (k1 + 2 * k2 + 2 * k3 + k4)
        return u_new

    def get_neighbors(self, loc):
        neighbors = [tuple((loc[i] + d[i]) % self.dim[i] for i in range(self.n_dim))
                     for d in self.directions]
        return neighbors

    def get_interaction_coef(self, i, j):
        return self.interaction_matrix[i][j]

    def run(self):
        result = pd.DataFrame(index=range(self.max_t + 1), columns=self.org_names, dtype=object)
        grids = [self.grid.get_concentrations_grid(org) for org in self.org_names]
        result.iloc[self.t] = grids
        while self.t < self.max_t:
            self.update()
            grids = [self.grid.get_concentrations_grid(org) for org in self.org_names]
            result.iloc[self.t] = grids
        return result


orgs = ["A", "B"]
interaction_matrix = [[0, 0.02], [-0.02, 0]]
sim = Simulation(dim=[10,10], organisms=orgs, interaction_matrix=interaction_matrix,
                 gram_per_cell=10, init_conc="data", max_t=5000)
start = time.time()
res = sim.run()
end = time.time()
print("time:", end - start)
# print(res)

n = len(res['A'][0])
m = len(res['A'][0][0])

# Species to plot — set to ['A', 'B'] for both, or ['A'] / ['B'] for one
species_to_plot = ['A', 'B']

plt.figure(figsize=(10, 6))

for sp in species_to_plot:
    data = res[sp]
    for i in range(n):
        for j in range(m):
            values = [timepoint[i][j] for timepoint in data]
            plt.plot(res.index, values, label=f"{sp} [{i},{j}]")

plt.xlabel('t')
plt.ylabel('Population')
plt.title(f"Population over time for species {', '.join(species_to_plot)}")
plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
plt.grid(True)
plt.tight_layout()
plt.show()

# k = 1/10000
# t_max = 10000
# conc = np.zeros([t_max, 2])
# conc[0] = [sim.grid.get_cell((0,0)).concentrations.get(orgs[0]),
#            sim.grid.get_cell((0,0)).concentrations.get(orgs[1])]
# for t in range(1, t_max):
#     sim.update(step_size=k)
#     conc[t] = [sim.grid.get_cell((0,0)).concentrations.get(orgs[0]),
#                sim.grid.get_cell((0,0)).concentrations.get(orgs[1])]
#
# concentrations = pd.DataFrame(conc, columns=orgs)
# print(concentrations)
#
# concentrations.plot()
# plt.show()


