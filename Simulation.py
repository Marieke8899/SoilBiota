import itertools
import time
from datetime import datetime
import warnings
import multiprocessing as mp
import shutil

# from scipy.sparse.csgraph import laplacian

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
    def __init__(self, dim, gram_per_cell=1/8, organisms=None, interaction_matrix=None,
                 step_size=1, max_t=365, model="reaction_diffusion",
                 solver="RK4", spread_conc="random", taxis=True, normalize=False, 
                 sprinkle_amount=0.001, save=False, print=False, seed_init=None, seed_som=None, 
                 death_rate_to_som=10, death_rates=None):
        self.seed_som = seed_som
        self.seed_init = seed_init
        self.save = save
        self.print = print
        self.dim = dim
        self.n_dim = len(dim)
        self.model = model
        self.solver = solver
        self.t = 0
        self.step_size = step_size
        self.max_t = max_t
        self.org_names = self.get_org_names(organisms)
        self.taxis = taxis
        self.normalize = normalize
        self.gram_per_cell = gram_per_cell
        self.death_rate_to_som = death_rate_to_som
        self.spread_conc = spread_conc
        self.sprinkle_amount = sprinkle_amount
        self.grid_size = self.get_grid_size()
        self.organisms = self.init_organisms(death_rates)
        self.growth_rate = self.get_growth_rate()
        self.lifespan = self.get_lifespan()
        self.biomass = self.get_biomass()
        self.grid = Grid.Grid(dim=self.dim, organisms=self.org_names,
                              gram_per_cell=gram_per_cell,
                              spread_conc=spread_conc, normalize=normalize, 
                              seed_init=seed_init)
        if seed_som is not None:
            np.random.seed(seed_som)
        self.interaction_matrix = self.init_interaction_matrix(interaction_matrix)
        self.dispersal_rates = self.get_dispersal_rates()
        self.SOM_avg = self.get_SOM_avg(gram_per_cell=gram_per_cell)
        if taxis:
            self.trophic_network = self.get_trophic_network()


    def init_interaction_matrix(self, interaction_matrix):
        """
        if interaction matrix is given, set self.interaction_matrix to it.
        otherwise, stop running.
        :param interaction_matrix: a matrix in the form of a list of lists, n x n
        :return: a numpy array containing the interaction matrix.
        If interaction_matrix is not given, the initialization is stopped.
        """
        n = len(self.org_names)
        if interaction_matrix is None:
            matrix = self.create_i_matrix()
            # return matrix
        elif type(interaction_matrix) == list:
            if len(interaction_matrix) == n:
                temp = [len(interaction_matrix[i]) == n for i in range(n)]
                if np.all(temp):
                    if self.print:
                        print("Initialized interaction matrix successfully.")
                    matrix = np.array(interaction_matrix)
                    # return matrix
        elif isinstance(interaction_matrix, np.ndarray):
            if interaction_matrix.shape == (n,n):
                matrix = interaction_matrix
                # return interaction_matrix
        matrix = matrix / self.gram_per_cell
        return matrix

    def create_i_matrix(self):
        path = "data/trophic_network.csv"
        network = pd.read_csv(path, index_col=0)
        network = network[self.org_names].loc[self.org_names]

        preds = np.sum(network, axis=1).values
        preds[preds==0] = 1
        preds = np.multiply(network, 1/preds[:, np.newaxis]) * .8

        prey = np.sum(network, axis=0).values
        prey[prey==0] = 1
        prey = np.multiply(network.T, 1/prey[:, np.newaxis]).T * -1

        i_matrix = (preds + prey.T) 
        return i_matrix.values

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
    
    def get_org_names(self, orgs):
        if orgs is None:
            path = "data/trophic_network.csv"
            network = pd.read_csv(path, index_col=0)
            orgs = network.index.values.tolist()
        return orgs 
    
    def init_organisms(self, death_rates):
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
            if death_rates is None:
                death_rate = data.loc[org]["death_rate"]
            else: 
                # death_rate is a dictionary
                death_rate = data.loc[org]["death_rate"]
                for sp in death_rates.keys():
                    if sp == org:
                        death_rate = death_rates[sp]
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

    def get_grid_size(self):
        """
        Calculates the length of a grid cell from the weight of soil in a grid cell.
        :param gram_per_cell: gram of soil per grid cell
        :return: length of grid cell in mm
        """
        del_x = self.gram_per_cell ** (1 / 3) * 10
        return del_x

    def get_dispersal_rates(self):
        """
        returns the dispersal rates of all organisms in a list.
        :return: a list of dispersal rates.
        """
        disp_rates = []
        for g in self.organisms:
            disp_rates.append(g.dispersal_rate)
        if self.print:
            print("dispersal rates:", disp_rates)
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
    
    def get_growth_rate(self):
        """
        Returns a np array that contains the growth rates of all organisms, 
        in order of self.orgs. 
        
        :return: array of growth rates. 
        """
        temp = np.array([i.growth_rate for i in self.organisms])
        return temp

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
        b = self.growth_rate
        A = self.interaction_matrix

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

    def sprinkle_SOM(self):
        """
        Add SOM at every time step. SOM is added uniformly at random, with an average
        of "amount" of the average SOM concentration per grid cell.
        :amount: between 0 and 1, fraction of the average SOM concentration per grid cell
        that is added.
        :return: the extra SOM, a matrix of shape self.dim.
        """
        high = 2 * self.SOM_avg * self.sprinkle_amount * self.step_size
        extra_SOM = np.random.uniform(low=0, high=high, size=self.dim)
        return extra_SOM

    def dying_orgs(self, u, death_rate=None):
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
            death_rate = self.step_size / (self.lifespan * self.death_rate_to_som)
        death_rate["SOM"] = 0

        # amount of dying organisms per group
        dying = np.array(death_rate).reshape(len(self.org_names),1,1) * u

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
        # matplotlib.use("TkAgg")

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

    def plot_gif(self, results, path):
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
            f"{path}/simulation.gif",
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

    def plot_summed(self, res_summed, path):
        """
        Plots the summed biomass of each organism over time.
        :param res_summed: the dataframe containing the average concentrations at each
                        time step.
        """
        plt.figure(figsize=(10, 6))

        for org in self.org_names:
            data = res_summed[org]
            plt.plot(res_summed.index * self.step_size, data, label=org)

        plt.xlabel('t')
        plt.ylabel('Total biomass')
        plt.title(
            f"Total biomass over time")
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        if self.save:
            plt.savefig(f"{path}/summed.png")
        plt.close()

    def save_results(self, result, result_summed, path):
        """
        Saves the results of the simulation to the results/runs/ folder. Prints a confirmation
        after files are saved.
        :param result: the dataframe containing the concentrations at each time step.
        :param result_avg: the dataframe containing the average concentrations at each
                           time step.
        """

        result.index = result.index * self.step_size
        result_summed.index = result_summed.index * self.step_size
        # result.to_csv(f"{path}/results.csv")
        # result_summed.to_csv(f"{path}/results_summed.csv")
        result.to_pickle(f"{path}/results.pkl")
        result_summed.to_pickle(f"{path}/results_summed.pkl")
        if self.print:
            print("results saved!")

    def pretty_print(i_matrix, orgs):
        i_matrix = pd.DataFrame(data=i_matrix, index=orgs, columns=orgs)
        return i_matrix.round(2)

    def save_metadata(self, path, runtime, finished_running):
        """
        Saves the important information in a txt file about this simulation run. 
        
        :param path: folder in which metadata is saved. 
        """
        i = np.where(np.array(self.org_names) == "mites_omni")[0]
        growth_rate_mites = self.growth_rate[i][0]

        f = open(f"{path}/metadata.txt", "w")
        i_matrix = pd.DataFrame(self.interaction_matrix, columns=self.org_names, 
                                index=self.org_names).round(3)
        text = f"Number of organisms: {len(self.org_names)}. \n" + \
                f"Organism names: {self.org_names} \n\n" + \
                f"Interaction matrix:\n {i_matrix.to_string()} \n" + \
                f"Mean interaction matrix: {np.mean(i_matrix.values)}\n\n" + \
                f"Dimension grid: {self.dim} \n" + \
                f"Gram of soil per grid cell: {self.gram_per_cell} g \n\n" + \
                f"PDE solver: {self.solver} \n" + \
                f"Step size: {self.step_size}\n" + \
                f"Max t: {self.max_t}\n" + \
                f"Initialization: {self.spread_conc}\n" + \
                f"Model: {self.model} \n" + \
                f"Taxis: {self.taxis} \n" + \
                f"Sprinkled amount: {self.sprinkle_amount}\n" + \
                f"Death rate --> SOM: {self.death_rate_to_som}\n" + \
                f"Growth rate mites: {growth_rate_mites}\n" + \
                f"Seed_SOM: {self.seed_som}\n" + \
                f"Seed_init: {self.seed_init}\n\n" + \
                f"Runtime: {round(runtime, 2)} seconds\n" + \
                f"Finished running: {finished_running}"

        f.write(text)
        f.close()

    def run(self):
        """
        Runs the simulation, starting from t = 0 until t = max_t - 1. At each time step,
        the concentrations of all organisms in the entire grid are stored in a pandas
        dataframe. The index of the dataframe is the time step, and the columns are the
        organism names. The values are numpy arrays of the concentrations of the
        organisms at each location in the grid.
        :return: the dataframe containing the concentrations at each time step.
        """
        start = time.time()
        result = pd.DataFrame(index=range(self.max_t + 1), columns=self.org_names,
                              dtype=object)
        result_summed = pd.DataFrame(index=range(self.max_t + 1), columns=self.org_names)
        grids = [self.grid.get_concentrations_grid(org) for org in self.org_names]
        result.iloc[self.t] = grids
        result_summed.iloc[self.t] = [np.sum(grid) for grid in grids]

        pbar = tqdm(total=self.max_t)
        while (self.t < self.max_t and
               not np.isnan(self.grid.get_all_concentrations()).any()):
            self.update()
            pbar.update(1)
            grids = [self.grid.get_concentrations_grid(org) for org in self.org_names]
            result.iloc[self.t] = grids
            result_summed.iloc[self.t] = [np.sum(grid) for grid in grids]
        pbar.close()

        end = time.time()
        runtime = end - start
        if self.print:
            print("Time:", round(runtime, 2), "seconds. \n\n")

        print_t = self.t
        finished_running = (self.t == self.max_t)
        if np.isnan(self.grid.get_all_concentrations()).any():
            print("Simulation ended early because concentration blew up, at t =", self.t)
            result = result.iloc[0:self.t]
            result_summed = result_summed.iloc[0:self.t]
            print_t = self.t - 1
        if self.print:
            print("---------------------------------------")
            print(f"initial concentrations:")
            for org in self.org_names:
                print(f"sum of {org}:", round(result_summed.iloc[0][org], 2))
            print(f"\nresults at {print_t}:")
            for org in self.org_names:
                print(f"sum of {org}:", round(result_summed.iloc[print_t][org], 2))

        if self.save != False:
            if isinstance(self.save, bool):
                date_time = str(datetime.now())
                path = f"results/runs/res_{date_time}"
            else: 
                path = self.save
            if os.path.exists(path):
                shutil.rmtree(path)
            os.makedirs(path)
            self.save_metadata(path, runtime, finished_running)

        self.plot_summed(result_summed, path)
        # self.plot_gif(result, path)
        # self.plot_spatiotemporal(result)
        if self.save:
            self.save_results(result, result_summed, path)
        return result, result_summed, path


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
#                  gram_per_cell=1, max_t=100, solver="RK4",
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
# orgs = ["prey", "predator"]
# interaction_matrix = [[0, -1],
#                       [0.5, 0]]

# interaction_matrix = [[0, -1, 0.5],     # effect on nematodes
#                       [0.5, 0, 0],      # effect on mites
#                       [-0.5, 0, 0]] # effect on SOM
# orgs = ["nematodes_root", "mites_omni", "SOM"]
# interaction_matrix = [[0, -1, 0, 0, 0.5],     # effect on nematodes
#                       [0.5, 0, 0, 0.5, 0],      # effect on mites
#                       [0, 0, 0, -1, 0.5],     # effect on fungi
#                       [0, -1, 0.5, 0, 0],               # effect on springtails
#                       [-1, 0, -1, 0, 0]]               # effect on SOM
# orgs = ["nematodes_root", "mites_omni", "fungi", "springtails", "SOM"]

# interaction_matrix, orgs = create_i_matrix()
# pretty_print(interaction_matrix, orgs)

# dt = 1
# np.random.seed(0)
# sim = Simulation(dim=[20,20], 
#                     gram_per_cell=1/8, max_t=int(365/dt), solver="RK4",
#                     model="reaction_diffusion", step_size=dt, spread_conc="random",
#                     taxis=True, normalize=False, sprinkle_amount=0.0001, save=True)
# sim.run()