import itertools
import time
import warnings
import multiprocessing as mp

from scipy.sparse.csgraph import laplacian

import Grid
import Organism
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from matplotlib.widgets import Slider
import matplotlib
from matplotlib import animation
import os
import imageio.v2 as imageio
import math
from tqdm import tqdm


class Simulation:
    def __init__(self, dim, organisms, gram_per_cell, interaction_matrix=None,
                 step_size=1/10, max_t=1000, model="simple_dispersion",
                 solver="FE", spread_conc="random", taxis=False, normalize=False):
        self.dim = dim
        self.n_dim = len(dim)
        self.model = model
        self.solver = solver
        self.t = 0
        self.step_size = step_size
        self.max_t = max_t
        self.org_names = organisms
        self.taxis = taxis
        self.normalize = normalize
        self.grid_size = self.get_grid_size(gram_per_cell)
        self.organisms = self.init_organisms(gram_per_cell)
        self.lifespan = self.get_lifespan()
        self.biomass = self.get_biomass()
        self.grid = Grid.Grid(dim=self.dim, organisms=organisms,
                              gram_per_cell=gram_per_cell,
                              spread_conc=spread_conc, normalize=normalize)
        self.interaction_matrix = self.init_interaction_matrix(interaction_matrix,
                                                               gram_per_cell)
        self.dispersal_rates = self.get_dispersal_rates()
        self.SOM_avg = self.get_SOM_avg(gram_per_cell=gram_per_cell)
        if taxis:
            self.trophic_network = self.get_trophic_network()

    def init_interaction_matrix(self, interaction_matrix, gram_per_cell):
        """
        if interaction matrix is given, set self.interaction_matrix to it.
        otherwise, stop running.
        :param interaction_matrix: a matrix in the form of a list of lists, n x n
        :return: a dataframe containing the interaction matrix, where the index and
        columns are the organism names. If interaction_matrix is not given, the
        initialization is stopped.
        """
        n = len(self.org_names)
        if interaction_matrix is None:
            print("Interaction matrix is not given, stopped running.")
            exit()
        elif type(interaction_matrix) == list:
            if len(interaction_matrix) == n:
                temp = [len(interaction_matrix[i]) == n for i in range(n)]
                if np.all(temp):
                    print("Initialized interaction matrix successfully.")
                    matrix = (pd.DataFrame(data=interaction_matrix, index=self.org_names,
                                           columns=self.org_names)
                              / gram_per_cell)
                    return matrix
        print("Interaction matrix is in wrong format, please give a n x n list.")
        exit()

    def get_trophic_network(self):
        """
        Gets correct data file which contains the trophic network. Then it only keeps
        the relevant rows and columns.
        :return: A n x n
        """
        if self.org_names[0] == "prey" or self.org_names[0] == "predator":
            data = pd.read_csv("data/trophic_network_preypred.csv", index_col=0)
        else:
            data = pd.read_csv("data/trophic_network.csv", index_col=0)
        trophic_network = pd.DataFrame(index=self.org_names, columns=self.org_names)
        for org1 in self.organisms:
            for org2 in self.organisms:
                trophic_network.loc[org1.name, org2.name] = data.loc[org1.name, org2.name]
        return trophic_network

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
            lifespan = data.loc[org]["lifespan"]
            biomass = data.loc[org]["max_biomass"]
            temp = Organism.Organism(name=org, dispersal_rate=dispersal_rate,
                                     birth_rate=birth_rate, death_rate=death_rate,
                                     lifespan=lifespan, biomass=biomass)
            orgs.append(temp)
        return orgs

    def calc_dispersal_rate(self, disp_range):
        """
        Calculates the dispersal rate from the dispersal range given by Timo.
        :param disp_range: dispersal ranges from Timo's thesis.
        :return: list of dispersal rates
        """
        disp_range_mean = disp_range / 2
        disp_rate = ((5 / self.grid_size) * (disp_range_mean ** 2) /
                     (2 * self.n_dim))
        return disp_rate

    def get_grid_size(self, gram_per_cell):
        """
        Calculates the length of a grid cell from the weight of soil in a grid cell.
        :param gram_per_cell: gram of soil per grid cell
        :return: length of grid cell in mm
        """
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

    def get_lifespan(self):
        """
        returns the lifespan of all organisms in a list.
        :return: the lifespan of all organisms in a list.
        """
        temp = []
        for g in self.organisms:
            temp.append(g.lifespan)
        lifespans = pd.Series(index=self.org_names, data=temp)
        return lifespans

    def get_biomass(self):
        """
        Returns the biomass of all organisms in a list.
        :return: the biomass of all organisms in a list.
        """
        temp = []
        for g in self.organisms:
            temp.append(g.biomass)
        biomass = pd.Series(index=self.org_names, data=temp)
        return biomass

    def get_SOM_avg(self, gram_per_cell):
        """
        returns the average SOM per grid cell, according to orgs_per_gram.csv.
        :param gram_per_cell: the amount of soil in a grid cell.
        :return: the average SOM per grid cell
        """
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
        based on what is given in self.solver.

        if SOM is one of the 'organisms', then SOM is sprinkeled in at each time step.
        it also calculates how much biomass of organisms die off and becomes SOM,
        and adds that to the SOM.

        finally, it normalizes the concentrations over the entire grid, so all
        concentrations in all grid cells summed equal 1.
        """

        u = self.grid.get_all_concentrations()
        b = np.array([i.growth_rate for i in self.organisms])
        A = np.array(self.interaction_matrix)

        if self.solver == "FE":
            fu = self.pde(u, b, A)
            u_new = self.forward_euler(u, fu)
        elif self.solver == "RK4":
            u_new = self.RK4(u, A, b)

        u_new[u_new < 0] = 0
        self.grid.set_all_concentrations(u_new)

        if "SOM" in self.org_names:
            dying = self.dying_orgs(u_new)
            u_new = u_new + dying
            self.grid.set_all_concentrations(u_new)
            u_new_SOM = self.grid.get_concentrations_grid("SOM")
            extra_SOM = self.sprinkle_SOM()
            u_new_SOM += extra_SOM
            self.grid.set_concentrations_org("SOM", u_new_SOM)

        if self.normalize:
            u_new = self.normalize_conc()
            self.grid.set_all_concentrations(u_new)

        self.t += 1

    def pde(self, u, b, A, shift=0):
        """
        Calculates du/dt of the PDE.
        du/dt = u * (b + A * u) + dispersal_term, where dispersal_term depends on the
        model.
        may also add taxis term, if taxis is True.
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
            du += self.reaction_diffusion_term(u)
        if self.taxis:
            du += self.taxis_term(u)
        return du

    def laplacian(self, u):
        """
        Calculates the laplacian of u.
        :param u: a matrix of all concentrations in the grid of all species.
        :return: a matrix of the same shape as u, containing the derivatives.
        """
        temp = np.zeros_like(u)
        for d in range(len(self.dim)):
            temp += (np.roll(u, 1, axis=d+1) + np.roll(u, -1, axis=d+1) - 2 * u)
        temp = temp / (self.grid_size ** 2)
        return temp

    def taxis_term(self, u, c = 1):
        """
        Calculates the taxis term of u, which is c_i ∇ · (u_i ∇ B_i), where
        B_i the sum of the concentrations of the prey of species i.
        :param u: concentrations in the grid of all species.
        :param c: drift tendency
        TODO: maybe c needs to be specific to species, maybe not, tune this parameter!!
        :return: a matrix of the same shape as u, containing the influence of taxis
        """
        B = np.tensordot(self.trophic_network.values, u, axes=([1], [0]))
        gradBx = (np.roll(B, -1, axis=1) - np.roll(B, 1, axis=1)) / (2 * self.grid_size)
        gradBy = (np.roll(B, -1, axis=2) - np.roll(B, 1, axis=2)) / (2 * self.grid_size)
        flux_x = u * gradBx
        flux_y = u * gradBy
        taxis_term = ((np.roll(flux_x, -1, axis=1) - np.roll(flux_x, 1, axis=1))
                           / (2 * self.grid_size) + (np.roll(flux_y, -1, axis=2)
                            - np.roll(flux_y, 1, axis=2)) /
                           (2 * self.grid_size)).astype(np.float64)
        taxis_term_scaled = - taxis_term * c
        return taxis_term_scaled

    def reaction_diffusion_term(self, u):
        """
        In case that model is reaction_diffusion, this function calculates the
        diffusion term of the PDE, which is the Laplacian of u.
        \sum_{d=1}^{n} \frac{\partial^2 u}{\partial x_d^2}
        :param u: the concentrations of all species at all locations, a matrix of shape
                  (n_species, *self.dim).
        :return: the laplacian of u.
        """
        temp = self.laplacian(u)
        dispersal_rates = np.array(self.dispersal_rates)
        rd_term = (dispersal_rates.reshape((len(dispersal_rates),) + (1,) * self.n_dim) *
                    temp)
        return rd_term

    def forward_euler(self, u, fu):
        """
        Calculates the next step using forward Euler method, which is given by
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
        Calculates the next step using the Runge-Kutta 4th order method.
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

    def sprinkle_SOM(self, amount=0.01):
        """
        Add SOM at every time step. SOM is added uniformly at random, with an average
        of "amount" of the average SOM concentration per grid cell.
        :amount: between 0 and 1, fraction of the average SOM concentration per grid cell
        that is added.
        :return: the extra SOM, a matrix of shape self.dim.
        """
        high = 2 * self.SOM_avg * amount
        extra_SOM = np.random.uniform(low=0, high=high, size=self.dim)
        return extra_SOM

    def dying_orgs(self, u):
        """
        Calculates the biomass of dying organisms. We decided that 1/self.lifespan of
        organisms die during each full time step. So calculate how much of each organism
        dies and adds that biomass to SOM.
        :param u: concentrations of all species at all locations, a matrix.
        :return: the change of all biomass. For the dying orgs, negative values,
        for SOM, positive values that equal the absolute value of the sum of all dying
        orgs.
        """
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            death_rate = 1 / self.lifespan
        death_rate["SOM"] = 0

        # amount of dying organisms per group
        dying = np.array(death_rate).reshape(len(self.org_names),1,1) * u
        dying = dying * self.step_size

        extra_SOM = np.sum(dying, axis=0)
        i_SOM = self.org_names.index("SOM")
        dying = -dying
        dying[i_SOM] = extra_SOM

        return dying

    def normalize_conc(self):
        """
        Gets the concentrations of all organisms over the grid and normalizes them.
        The concentrations of all organisms over all grid cells equal 1.
        :return: normalized concentrations.
        """
        u = self.grid.get_all_concentrations()
        total_conc = sum(sum(sum(u)))
        u_normalized = u / total_conc
        return u_normalized

    def plot_spatiotemporal(self, results):
        """
        Makes a spatiotemporal plot of the results. It includes a slider for the time
        steps, so you can scroll through the time. All organism groups are side by side,
        with their own grid.
        :param results: a dataframe of the concentrations at each time step in each grid
        cell.
        """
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

    def plot_gif(self, results):
        """
        Makes a gif of the spatiotemporal results. All organism groups are side by side,
        with their own grid.
        :param results: a dataframe of the concentrations at each time step in each grid
        cell.
        """
        os.makedirs("results", exist_ok=True)

        orgs_minmax = {
            org: (np.min([np.min(grid) for grid in results[org]]),
                  np.max([np.max(grid) for grid in results[org]]))
            for org in self.org_names
        }

        frames = len(results[self.org_names[0]])

        fig, axes = plt.subplots(
            1, len(self.org_names),
            figsize=(6 * len(self.org_names), 5),
            dpi=60
        )

        ims = []
        for ax, sp in zip(axes, self.org_names):
            vmin, vmax = orgs_minmax[sp]
            im = ax.imshow(results[sp][0], cmap="Greens", vmin=vmin, vmax=vmax)
            plt.colorbar(im, ax=ax)
            ims.append(im)

        fig.canvas.draw()  # draw once

        writer = imageio.get_writer(
            "results/simulation.gif",
            mode="I",
            duration=30 , # ms per frame = 5 fps
            loop=0
        )

        for frame in range(frames):
            t = frame * self.step_size

            for im, ax, sp in zip(ims, axes, self.org_names):
                im.set_data(results[sp][frame])
                ax.set_title(f"{sp} at t={round(t, 2)}")

            fig.canvas.draw()

            image = np.frombuffer(fig.canvas.tostring_rgb(), dtype=np.uint8)
            image = image.reshape(fig.canvas.get_width_height()[::-1] + (3,))

            writer.append_data(image)

            if frame % 50 == 0:
                print(f"Rendered {frame}/{frames}")

        writer.close()
        plt.close(fig)

        print("GIF saved: results/simulation.gif")

    def plot_summed(self, res_avg):
        """
        Plots the summed population of each organism over time.
        :param res_avg: the dataframe containing the average concentrations at each
                        time step.
        """
        plt.figure(figsize=(10, 6))

        for org in self.org_names:
            data = res_avg[org]
            plt.plot(res_avg.index * self.step_size, data, label=org)

        plt.xlabel('t')
        plt.ylabel('Total population')
        plt.title(
            f"Total population over time")
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        plt.savefig("results/figures/averages.png")
        plt.show()

    def save_results(self, result, result_avg):
        """
        Saves the results of the simulation to the results/ folder. Prints a confirmation
        after files are saved.
        :param result: the dataframe containing the concentrations at each time step.
        :param result_avg: the dataframe containing the average concentrations at each
                           time step.
        """
        result.to_csv("results/results.csv")
        result_avg.to_csv("results/results_average.csv")
        print("results saved!")

    def run(self):
        """
        Runs the simulation, starting from t = 0 until t = max_t - 1. At each time step,
        the concentrations of all organisms in the entire grid are stored in a pandas
        dataframe. The index of the dataframe is the time step, and the columns are the
        organism names. The values are numpy arrays of the concentrations of the
        organisms at each location in the grid.
        :return: the dataframe containing the concentrations at each time step.
        """
        result = pd.DataFrame(index=range(self.max_t + 1), columns=self.org_names,
                              dtype=object)
        result_avg = pd.DataFrame(index=range(self.max_t + 1), columns=self.org_names)
        grids = [self.grid.get_concentrations_grid(org) for org in self.org_names]
        result.iloc[self.t] = grids
        result_avg.iloc[self.t] = [np.mean(grid) for grid in grids]

        pbar = tqdm(total=self.max_t)
        while (self.t < self.max_t and
               not np.isnan(self.grid.get_all_concentrations()).any()):
            self.update()
            pbar.update(1)
            grids = [self.grid.get_concentrations_grid(org) for org in self.org_names]
            result.iloc[self.t] = grids
            result_avg.iloc[self.t] = [np.sum(grid) for grid in grids]
        pbar.close()

        print_t = self.t
        if np.isnan(self.grid.get_all_concentrations()).any():
            print("Simulation ended early because population blew up, at t =", self.t)
            result = result.iloc[0:self.t]
            result_avg = result_avg.iloc[0:self.t]
            print_t = self.t - 1
        print(f"initial concentrations:")
        for org in self.org_names:
            print(f"mean of {org}:", result_avg.iloc[0][org])
        print(f"results at {print_t}:")
        for org in self.org_names:
            print(f"mean of {org}:", result_avg.iloc[print_t][org])

        self.plot_summed(result_avg)
        # self.plot_gif(result)
        # self.plot_spatiotemporal(result)
        self.save_results(result, result_avg)
        return result, result_avg, self.t


# orgs = ["prey", "predator"]
# interaction_matrix = [[0, -1],          # effect on prey
#                       [.5, 0]]        # effect on predator
# sim = Simulation(dim=[10,10], organisms=orgs, interaction_matrix=interaction_matrix,
#                  gram_per_cell=1, init_conc="data", max_t=200, solver="RK4",
#                  model="reaction_diffusion", step_size=0.1, spread_conc="test",
#                  taxis=True)

# interaction_matrix = [[0, -1, 15],     # effect on nematodes
#                       [0.2, 0, 0],      # effect on mites
#                       [-0.1, 0.05, 0]] # effect on SOM
# orgs = ["nematodes_root", "mites_omni", "SOM"]
# sim = Simulation(dim=[50,50], organisms=orgs, interaction_matrix=interaction_matrix,
#                  gram_per_cell=1, init_conc="data", max_t=100, solver="RK4",
#                  model="reaction_diffusion", step_size=0.01, spread_conc="clusters",
#                  taxis=True)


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

def make_interaction_matrix(orgs):
    data = pd.read_csv("data/orgs_per_gram.csv", index_col=0)
    data = data.loc[orgs]
    trophic_network = pd.read_csv("data/trophic_network.csv", index_col=0)
    trophic_network = trophic_network.loc[orgs, orgs]
    i_matrix = np.zeros((len(orgs), len(orgs)))
    for i in range(len(orgs)):
        for j in range(len(orgs)):
            if trophic_network.iloc[i, j] == 1:
                # if trophic network_ij = 1, then i eats j
                max_biom_i = data.max_biomass.iloc[i]
                max_biom_j = data.max_biomass.iloc[j]

                avg_conc_i = data['mean'].iloc[i] * max_biom_i
                avg_conc_j = data['mean'].iloc[j] * max_biom_j

                half_sat_constant_i = data.monod_sat_constant.iloc[i]
                i_biom_eat_per_day = ((3/4) * max_biom_i * avg_conc_j /
                                     (half_sat_constant_i + avg_conc_j))
                print(f"max biomass eaten by {orgs[i]}", i_biom_eat_per_day)
                biom_needed = 0.25 * max_biom_i         # biomass should be 1/2 of max to reproduce

                days_to_reproduce = biom_needed / i_biom_eat_per_day
                print(f"days to reproduce for {orgs[i]} eating {orgs[j]}:", days_to_reproduce)

                # d is number of organisms needed to reproduce
                if orgs[j] != "SOM":
                    biom_prey = (3/8) * max_biom_j      # average biomass of prey
                else:
                    biom_prey = 1                       # biomass of SOM is just 1 gram
                d = biom_needed / biom_prey

                # c is amount i would consume of j per day at most
                biom_max_eat = (3/4) * max_biom_i   # it can at most eat 3/4 of its
                                                    # max biomass per day
                c = biom_max_eat / biom_prey


                a_ji = - i_biom_eat_per_day / biom_prey
                a_ij = biom_prey / biom_needed
                i_matrix[i,j] = a_ij
                i_matrix[j,i] = a_ji

                # i_matrix[i,j] = c / d
                # i_matrix[j,i] = - c




                # if orgs[i] != "SOM":
                #     biom_i_1 = .25 * data.max_biomass.iloc[i]
                #     biom_i_2 = 0.75 * data.max_biomass.iloc[i]
                # else:
                #     biom_i_1 = data.max_biomass.iloc[i]
                #     biom_i_2 = biom_i_1
                # if orgs[j] != "SOM":
                #     biom_j = .5 * data.max_biomass.iloc[j]
                # else:
                #     biom_j = data.max_biomass.iloc[j]
                # i_matrix[i,j] = biom_j / biom_i_1
                # i_matrix[j,i] = -1 * biom_i_2 / biom_j
    return i_matrix.tolist()




# interaction_matrix = [[0, -1, 1],     # effect on nematodes
#                       [0.2, 0, 0],      # effect on mites
#                       [-0.1, 0.05, 0]] # effect on SOM
# orgs = ["nematodes_root", "mites_omni", "SOM"]
# # orgs = ["nematodes_root", "mites_omni", "fungi", "springtails", "SOM"]
# # data = pd.read_csv("data/orgs_per_gram.csv", index_col=0).drop(['prey',
# #                                                                 'predator', 'C'])
# # orgs = data.index.tolist()
#
# interaction_matrix = make_interaction_matrix(orgs)
# interaction_matrix = [[0, -4.62, 116],     # effect on nematodes
#                       [0.649, 0, 0],      # effect on mites
#                       [-0.00025, 0, 0]] # effect on SOM

# df_imatrix = pd.DataFrame(interaction_matrix, index=orgs, columns=orgs)
# pd.set_option('display.max_columns', None)
# pd.options.display.precision = 3
# print(df_imatrix)
# eigvals,eigvecs = np.linalg.eig(df_imatrix)
# print(eigvals)

# # PRED-PREY WITH NORMALIZING DOES NOT WORK!
orgs = ["prey", "predator"]
interaction_matrix = [[0, -1],
                      [0.5, 0]]

# interaction_matrix = [[0, -1, 1],     # effect on nematodes
#                       [0.5, 0, 0],      # effect on mites
#                       [-0.5, 0, 0]] # effect on SOM
# orgs = ["nematodes_root", "mites_omni", "SOM"]
# rand = np.random.normal(-0.5, 1, 4)


print(interaction_matrix)
sim = Simulation(dim=[1,1], organisms=orgs, interaction_matrix=interaction_matrix,
                 gram_per_cell=1, max_t=1000, solver="RK4",
                 model="reaction_diffusion", step_size=0.1, spread_conc="random",
                 taxis=True, normalize=False)






start = time.time()
# res, res_avg, final_t = sim.run()
end = time.time()
print("time:", end - start, "seconds.")
