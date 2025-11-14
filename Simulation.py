import itertools
import time
import warnings

from scipy.sparse.csgraph import laplacian

import Grid
import Organism
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from matplotlib.widgets import Slider
import matplotlib
import math
from tqdm import tqdm


class Simulation:
    def __init__(self, dim, organisms, gram_per_cell, interaction_matrix=None,
                 init_conc="data", step_size=1/10, max_t=1000, model="simple_dispersion",
                 solver="FE", spread_conc="random", taxis=False):
        self.dim = dim
        self.n_dim = len(dim)
        self.model = model
        self.solver = solver
        self.t = 0
        self.step_size = step_size
        self.max_t = max_t
        self.org_names = organisms
        self.taxis = taxis
        self.grid_size = self.get_grid_size(gram_per_cell)
        self.organisms = self.init_organisms(gram_per_cell)
        self.grid = Grid.Grid(dim=self.dim, organisms=organisms,
                              gram_per_cell=gram_per_cell, method_init_conc=init_conc,
                              spread_conc=spread_conc)
        self.interaction_matrix = self.init_interaction_matrix(interaction_matrix,
                                                               gram_per_cell)
        self.dispersal_rates = self.get_dispersal_rates()
        self.SOM_avg = self.get_SOM_avg(gram_per_cell=gram_per_cell)
        if taxis:
            self.trophic_network = self.get_trophic_network()

    def init_interaction_matrix(self, interaction_matrix, gram_per_cell):
        """
        if interacion matrix is given, set self.interaction_matrix to it.
        if interaction_matrix == "random", create a random interaction matrix.
        if interaction_matrix == "data", create an interaction matrix based on data.
        :param interaction_matrix: either a matrix in the form of a list of lists, or
        the string "random" or "data".
        :return: a dataframe containing the interaction matrix, where the index and
        columns are the organism names.
        """
        n = len(self.org_names)
        if type(interaction_matrix) == list:
            temp = interaction_matrix
        elif interaction_matrix == "random":
            temp = np.random.uniform(low=-1, high=1, size=[n, n])
        elif interaction_matrix == "data":
            temp = self.get_interaction_matrix()
        else:
            temp = np.ones([n, n])
        matrix = (pd.DataFrame(data=temp, index=self.org_names, columns=self.org_names)
                  / gram_per_cell)
        return matrix

    def get_trophic_network(self):
        if self.org_names[0] == "prey" or self.org_names[0] == "predator":
            data = pd.read_csv("data/trophic_network_preypred.csv", index_col=0)
        else:
            data = pd.read_csv("data/trophic_network.csv", index_col=0)
        trophic_network = pd.DataFrame(index=self.org_names, columns=self.org_names)
        for org1 in self.organisms:
            for org2 in self.organisms:
                trophic_network.loc[org1.name, org2.name] = data.loc[org1.name, org2.name]
        return trophic_network

    def get_interaction_matrix(self):
        """
        if interaction matrix is given in the data, then get the matrix from
        data/ASV.abundance_data.csv.
        :return: a dataframe containing the interaction matrix, where the index and
        columns are the organism names.
        """
        data = pd.read_csv("data/ASV.abundance_data.csv", index_col=0).T
        data = data[self.org_names]
        interaction_matrix = pd.DataFrame(index=self.org_names, columns=self.org_names)
        for org in self.organisms:
            growth_rate = org.growth_rate
            print(org.name, ": ", growth_rate)
            U = data.values
            b = -growth_rate * np.ones(len(data))
            model = LinearRegression(fit_intercept=False)
            model.fit(U, b)
            interaction_matrix.loc[org.name] = model.coef_
        return interaction_matrix

    def init_organisms(self, gram_per_cell):
        """
        initializes the organisms based on data in data/orgs_per_gram.csv.
        :return: the list of Organism instances.
        """
        orgs = []
        data = pd.read_csv("data/orgs_per_gram.csv", index_col=0)
        for org in self.org_names:
            dispersal_range = data.loc[org]["disp_range"]
            dispersal_rate = self.calc_dispersal_rate(dispersal_range)
            birth_rate = data.loc[org]["birth_rate"]
            death_rate = data.loc[org]["death_rate"]
            temp = Organism.Organism(name=org, dispersal_rate=dispersal_rate,
                                     birth_rate=birth_rate, death_rate=death_rate)
            orgs.append(temp)
        return orgs

    def calc_dispersal_rate(self, disp_range):
        disp_range_mean = disp_range / 2
        disp_rate = ((5 / self.grid_size) * (disp_range_mean ** 2) /
                     (2 * self.n_dim))
        return disp_rate

    def get_grid_size(self, gram_per_cell):
        del_x = gram_per_cell ** (1 / 3) * 10
        return del_x

    def get_dispersal_rates(self):
        """
        returns the dispersal rates of all organisms in a list.
        :return: a list of dispersal rates.
        """
        disp_rates = []
        for g in self.organisms:
            disp_rates.append(g.dispersal_rate)
        return disp_rates

    def get_SOM_avg(self, gram_per_cell):
        data = pd.read_csv("data/orgs_per_gram.csv", index_col=0)
        try:
            avg = data.loc["SOM"]['mean']
        except KeyError:
            print("SOM is not in the data!")
            exit()
        return avg * gram_per_cell

    def update(self):
        """
        updates the grid by one time step. It either uses forward Euler or RK4,
        based on what is given in self.solver. Also updates the time.
        """
        start = time.time()

        u = self.grid.get_all_concentrations()  # shape: (n_species, n_x, n_y)
        b = np.array([i.growth_rate for i in self.organisms])
        A = np.array(self.interaction_matrix)

        if self.solver == "FE":
            fu = self.pde(u, b, A)
            u_new = self.forward_euler(u, fu)
        elif self.solver == "RK4":
            u_new = self.RK4(u, A, b)

        # TODO: IS THIS OKAY TO DO?
        u_new[u_new < 0] = 0

        self.grid.set_all_concentrations(u_new)

        u_new_SOM = self.grid.get_concentrations_grid("SOM")
        extra_SOM = self.sprinkle_SOM()
        u_new_SOM += extra_SOM
        self.grid.set_concentrations_org("SOM", u_new_SOM)

        duration = time.time() - start
        self.t += 1

    def pde(self, u, b, A, shift=0):
        """
        Calculates du/dt of the PDE.
        du/dt = u * (b + A * u) + dispersal_term, where dispersal_term depends on the
        model.
        :param u: a matrix of (dim + 1) dimensions. The first dimension is the species,
                  the other dimensions are the spatial dimensions. The values are the
                  concentrations of each species at each location.
        :param b: a vector of length n_species, containing the growth rates of each
                  species.
        :param A: the interaction matrix of shape (n_species, n_species).
        :param shift: the value of which u is shifted in case of RK4. Default is 0.
        :return: du/dt, a matrix of the same shape as u.
        """
        u = u + shift
        temp = b.reshape((len(b),) + (1,) * self.n_dim) + np.tensordot(A, u, axes=([1], [0]))
        du = u * temp
        if self.model == "simple_dispersion":
            dispersal = np.zeros_like(u)
            for axis in range(1, u.ndim):
                dispersal_rates = np.array(self.dispersal_rates)
                dispersal += (dispersal_rates.reshape(
                    (len(dispersal_rates),) + (1,) * self.n_dim) *
                              (np.roll(u, 1, axis=axis) +
                               np.roll(u, -1, axis=axis) - 2 * u))
            du += dispersal
        if self.model == "reaction_diffusion":
            dispersal_rates = np.array(self.dispersal_rates)
            du += self.reaction_diffusion_term(u, dispersal_rates)
        if self.taxis:
            du += self.taxis_term(u)
        return du

    def laplacian(self, u):
        temp = np.zeros_like(u)
        for d in range(len(self.dim)):
            temp += (np.roll(u, 1, axis=d+1) + np.roll(u, -1, axis=d+1) - 2 * u)
        temp = temp / (self.grid_size ** 2)
        return temp

    def taxis_term(self, u):
        # # TODO: what are values of c?? (species specific)
        B = np.tensordot(self.trophic_network.values, u, axes=([1], [0]))
        gradBx = (np.roll(B, -1, axis=1) - np.roll(B, 1, axis=1)) / (2 * self.grid_size)
        gradBy = (np.roll(B, -1, axis=2) - np.roll(B, 1, axis=2)) / (2 * self.grid_size)
        flux_x = u * gradBx
        flux_y = u * gradBy
        taxis_term = ((np.roll(flux_x, -1, axis=1) - np.roll(flux_x, 1, axis=1))
                           / (2 * self.grid_size) + (np.roll(flux_y, -1, axis=2)
                            - np.roll(flux_y, 1, axis=2)) /
                           (2 * self.grid_size)).astype(np.float64)
        taxis_term_scaled = - taxis_term * np.array(self.dispersal_rates).reshape(-1, 1, 1)
        return taxis_term_scaled

    def reaction_diffusion_term(self, u, dispersal_rates):
        """
        In case that model is reaction_diffusion, this function calculates the
        diffusion term of the PDE, which is the Laplacian of u.
        \sum_{d=1}^{n} \frac{\partial^2 u}{\partial x_d^2}
        :param u: the concentrations of all species at all locations, a matrix of shape
                  (n_species, *self.dim).
        :return: the laplacian of u.
        """
        temp = self.laplacian(u)
        rd_term = (dispersal_rates.reshape((len(dispersal_rates),) + (1,) * self.n_dim) *
                    temp)
        return rd_term

    def forward_euler(self, u, fu):
        """
        calculates the next step using forward Euler method, which is given by
        u_new = u + step_size * pde(u).
        :param u: the concentrations of all species at all locations, a matrix of shape
                  (n_species, *self.dim).
        :param fu: the value of the LHS of the PDE at u, i.e. pde(u).
        :return: the new values of the concentrations u.
        """
        u_new = u + self.step_size * fu
        return u_new

    def RK4(self, u, A, b):
        """
        calculates the next step using the Runge-Kutta 4th order method.
        :param u: the concentrations of all species at all locations, a matrix of shape
                  (n_species, *self.dim).
        :param A: the interaction matrix.
        :param b: the growth rates.
        :return: the new values of the concentrations u.
        """
        k1 = self.step_size * self.pde(u, b, A)
        k2 = self.step_size * self.pde(u, b, A, (1 / 2) * k1)
        k3 = self.step_size * self.pde(u, b, A, (1 / 2) * k2)
        k4 = self.step_size * self.pde(u, b, A, k3)
        u_new = u + (1 / 6) * (k1 + 2 * k2 + 2 * k3 + k4)
        return u_new

    def sprinkle_SOM(self):
        """
        Add SOM at every time step. SOM is added uniformly at random, with an average
        of 0.1% of the average SOM concentration per grid cell.
        :return: the extra SOM, a matrix of shape self.dim.
        """
        high = 2 * self.SOM_avg * 0.001
        extra_SOM = np.random.uniform(low=0, high=high, size=self.dim)
        return extra_SOM

    def plot_spatiotemporal(self, results):
        matplotlib.use("TkAgg")

        orgs_minmax = {org: (np.min([np.min(grid) for grid in results[org]]),
                            np.max([np.max(grid) for grid in results[org]]))
                            for org in self.org_names}

        fig, axes = plt.subplots(1, len(self.org_names),
                                 figsize=(6 * len(self.org_names), 5))
        plt.subplots_adjust(bottom=0.2)

        ims = []
        for ax, sp in zip(axes, self.org_names):
            vmin, vmax = orgs_minmax[sp]
            im = ax.imshow(results[sp][0], cmap="Greens", vmin=vmin, vmax=vmax)
            ax.set_title(f"{sp} at t={0}")
            plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
            ims.append(im)

        ax_slider = plt.axes([0.25, 0.05, 0.5, 0.03])
        time_slider = Slider(ax_slider, 'Time', 0,
                             (len(results) - 1) * self.step_size,
                             valinit=0, valstep=self.step_size)

        def update(t):
            t_idx = int(round(t / self.step_size))
            for im, ax, sp in zip(ims, axes, self.org_names):
                im.set_data(results[sp][t_idx])
                ax.set_title(f"{sp} at t={round(t, 2)}")
            fig.canvas.draw_idle()

        time_slider.on_changed(update)
        plt.show()

    def plot_averages(self, res_avg):
        """
        Plots the average population of each organism over time.
        :param res_avg: the dataframe containing the average concentrations at each
                        time step.
        """
        plt.figure(figsize=(10, 6))

        for org in self.org_names:
            data = res_avg[org]
            plt.plot(res_avg.index * self.step_size, data, label=org)

        plt.xlabel('t')
        plt.ylabel('Average population')
        plt.title(
            f"Average population over time")
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        plt.show()

    def save_results(self, result, result_avg):
        """
        saves the results of the simulation to the results/ folder.
        :param result: the dataframe containing the concentrations at each time step.
        :param result_avg: the dataframe containing the average concentrations at each
                           time step.
        """
        result.to_csv("results/results.csv")
        result_avg.to_csv("results/results_average.csv")
        print("results saved!")

    def run(self):
        """
        Runs the simulation, starting from t = 0 until t = max_t. At each time step,
        the concentrations of all organisms in the entire grid are stored in a pandas
        dataframe. The index of the dataframe is the time step, and the columns are the
        organism names. The values are numpy arrays of the concentrations of the
        organisms at each location in the grid.
        :return: the dataframe containing the concentrations at each time step.
        """
        result = pd.DataFrame(index=range(self.max_t + 1), columns=self.org_names, dtype=object)
        result_avg = pd.DataFrame(index=range(self.max_t + 1), columns=self.org_names)
        grids = [self.grid.get_concentrations_grid(org) for org in self.org_names]
        result.iloc[self.t] = grids
        result_avg.iloc[self.t] = [np.mean(grid) for grid in grids]

        pbar = tqdm(total=self.max_t)
        while self.t < self.max_t and not np.isnan(self.grid.get_all_concentrations()).any():
            self.update()
            pbar.update(1)
            grids = [self.grid.get_concentrations_grid(org) for org in self.org_names]
            result.iloc[self.t] = grids
            result_avg.iloc[self.t] = [np.mean(grid) for grid in grids]
        pbar.close()
        if np.isnan(self.grid.get_all_concentrations()).any():
            print("Simulation ended early because population blew up, at t =", self.t)
            print(f"results at {self.t-1}:")
            print("mean of nematodes:", result_avg.iloc[self.t - 1]["nematodes_root"])
            print("mean of mites:", result_avg.iloc[self.t - 1]["mites_omni"])
            print("mean of SOM:", result_avg.iloc[self.t - 1]["SOM"])
            result = result.iloc[0:self.t]
            result_avg = result_avg.iloc[0:self.t]

        self.plot_averages(result_avg)
        self.plot_spatiotemporal(result)
        # self.save_results(result, result_avg)
        return result, result_avg, self.t


# orgs = ["prey", "predator"]
# interaction_matrix = [[0, -1],          # effect on prey
#                       [.5, 0]]        # effect on predator
# sim = Simulation(dim=[10,10], organisms=orgs, interaction_matrix=interaction_matrix,
#                  gram_per_cell=1, init_conc="data", max_t=200, solver="RK4",
#                  model="reaction_diffusion", step_size=0.1, spread_conc="test",
#                  taxis=True)


# interaction_matrix = [[0, -.8, 15],
#                       [0.5, 0, 0],
#                       [-0.1, 0.1, 0]] # THIS IS PRETTY GOOD?

# interaction_matrix = [[0, -1, 15],
#                       [0.5, 0, 0],
#                       [-0.08, 0.11, 0]] # compare with the one below, only bottom left is changed

interaction_matrix = [[0, -1, 15],     # effect on nematodes
                      [0.2, 0, 0],      # effect on mites
                      [-0.1, 0.05, 0]] # effect on SOM
orgs = ["nematodes_root", "mites_omni", "SOM"]
sim = Simulation(dim=[50, 50], organisms=orgs, interaction_matrix=interaction_matrix,
                 gram_per_cell=0.125, init_conc="data", max_t=500, solver="RK4",
                 model="reaction_diffusion", step_size=0.01, spread_conc="clusters",
                 taxis=True)


# orgs = ["nematodes_root", "mites_omni", "fungi", "springtails", "SOM"]
# interaction_matrix = [[0, -.6, 0, 0, 15],     # effect on nematodes
#                       [0.5, 0, 0, 0.5, 0],      # effect on mites
#                       [0, 0, 0, 0, 5],      # effect on fungi
#                       [0, -0.2, 0.3, 0, 0],      # effect on springtails
#                       [-0.01, 0.01, 0.0001, 0.01, 0]] # effect on SOM
# sim = Simulation(dim=[80,10], organisms=orgs, interaction_matrix=interaction_matrix,
#                  gram_per_cell=1, init_conc="data", max_t=0, solver="RK4",
#                  model="reaction_diffusion", step_size=0.01, spread_conc="clusters",
#                  taxis=True)

start = time.time()
res, res_avg, final_t = sim.run()
res_avg = res_avg.iloc[0:final_t]
res = res.iloc[0:final_t]
# with warnings.catch_warnings(record=True) as w:
#     res = sim.run()
#     if len(w) > 0:
#         print("Warnings during simulation")
end = time.time()
print("time:", end - start)

# PLOT AVERAGES


#
# # PLOT SPECIES AT ALL LOCATIONS
# n = len(res[orgs[0]][0])
# m = len(res[orgs[0]][0][0])
#
# # Species to plot — set to ['A', 'B'] for both, or ['A'] / ['B'] for one
# species_to_plot = res.columns
#
# plt.figure(figsize=(10, 6))
#
# for sp in species_to_plot:
#     data = res[sp]
#     for i in range(n):
#         for j in range(m):
#             values = [timepoint[i][j] for timepoint in data]
#             plt.plot(res.index, values, label=f"{sp} [{i},{j}]")
#
# plt.xlabel('t')
# plt.ylabel('Population')
# plt.title(f"Population over time for species {', '.join(species_to_plot)}")
# # plt.legend()
# plt.grid(True)
# plt.tight_layout()
# plt.show()
#
#

# matplotlib.use("TkAgg")
# # assume res['A'] and res['B'] are lists of n x m arrays (one per time step)
# from matplotlib.widgets import Slider
#
# # get species names automatically from DataFrame columns
# species = res.columns
# res = res[0:final_t]
# n_steps = len(res)
#
# # compute global min/max for each species
# species_minmax = {
#     sp: (np.min([np.min(grid) for grid in res[sp]]),
#          np.max([np.max(grid) for grid in res[sp]]))
#     for sp in species
# }
#
# # initial time step
# t0 = 0
#
# # figure and axes (one subplot per species)
# fig, axes = plt.subplots(1, len(species), figsize=(6*len(species), 5))
# if len(species) == 1:  # if only one species, make axes iterable
#     axes = [axes]
# plt.subplots_adjust(bottom=0.2)
#
# # store imshow handles so we can update them later
# ims = []
# for ax, sp in zip(axes, species):
#     vmin, vmax = species_minmax[sp]
#     im = ax.imshow(res[sp][t0], cmap="viridis", vmin=vmin, vmax=vmax)
#     ax.set_title(f"{sp} at t={t0}")
#     plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
#     ims.append(im)
#
# # slider axis (x, y, width, height)
# ax_slider = plt.axes([0.25, 0.05, 0.5, 0.03])
# time_slider = Slider(ax_slider, 'Time', 0, n_steps-1, valinit=t0, valstep=1)
#
# # update function
# def update(t):
#     t = int(t)
#     for im, ax, sp in zip(ims, axes, species):
#         im.set_data(res[sp][t])
#         ax.set_title(f"Species {sp} at t={t}")
#     fig.canvas.draw_idle()
#
# time_slider.on_changed(update)
# plt.show()
# #
#

