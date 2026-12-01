import numpy as np
import pandas as pd
import Cell
from copy import deepcopy
from sklearn.datasets import make_blobs
from sympy import symbols, solve, exp
import scipy.stats as stats


class Grid:
    def __init__(self, dim, organisms, gram_per_cell, spread_conc, normalize, seed_init):
        self.dim = dim
        self.organisms = organisms
        self.gram_per_cell = gram_per_cell
        self.grid = self.init_grid()
        self.init_cells(spread_conc, normalize, seed_init)

    def init_grid(self):
        """
        Makes the grid cells and initializes self.grid.
        :return: A dictionary containing the grid cells, where the keys are the
        locations as tuples.
        """
        grid = {}
        for loc in np.ndindex(tuple(self.dim)):
            conc = {org: 0 for org in self.organisms}
            cell = Cell.Cell(list(loc), concentrations=conc)
            grid[loc] = cell
        return grid

    def init_uniform(self, avg):
        """
        Initializes the grid such that the concentrations are uniformly distributed.
        :param avg: average concentration of org
        :return: numpy array of size self.dim containing concentrations
        """
        conc = np.random.uniform(low=0, high=2 * avg, size=self.dim)
        return conc

    def init_clusters(self, org, data):
        """
        Calculates the concentrations for organism org so that the concentrations
        are clustered.
        First, the total concentration is calculated in number of individuals.
        Then the min and max cluster sizes are taken from the data, from Timo's thesis.
        Then the amount of clusters n are calculated, and n cluster sizes are sampled
        (so the sum of those clusters are approximately equal to the number of
        individuals).
        Next, the centers of clusters are determined.
        Then, the standard deviation of the cluster centers is calculated, according
        to the formula from Timo's thesis.
        The number of points that is divided into the clusters is the product of the
        dimension multiplied by 10, to minimize complexity.
        Next, the blobs are calculated, and the blobs are converted into biomass.

        :param org: organism of which we want to calculate the concentrations
        :param data: data set containing avg, biomass, etc.
        :return: numpy array of size self.dim containing concentrations
        """
        # print("start with clusters for ", org)
        try:
            avg = data.loc[org]['mean']
        except KeyError:
            print(org, " is not in the data!")
            exit()

        total_n = avg * np.prod(self.dim) / data["max_biomass"].loc[org]
        min_n_cluster = data.loc[org]["min_indiv"]
        max_n_cluster = data.loc[org]["max_indiv"]
        n_clusters = max(1, int(total_n / ((min_n_cluster + max_n_cluster) / 2)))

        n_per_cluster = np.random.uniform(low=min_n_cluster, high=max_n_cluster,
                                          size=n_clusters).astype(int)
        centers = [[np.random.randint(0, d) for d in self.dim] for _ in
                   range(n_clusters)]
        actual_total_n = np.sum(n_per_cluster)

        def calc_sd(x, org):
            if org == "bacteria":
                x = x / (3.25 * (10 ** 9))
            elif org == "fungi":
                x = x / (3.5 * (10 ** 8))
            elif org == "nematode_root":
                x = x / 3
            return -0.000013574 * (x ** 2) + 0.0180034 * x + 0.920899

        sd_per_cluster = [calc_sd(x, org) for x in n_per_cluster]
        n_samples = np.prod(self.dim) * 10
        X, y = make_blobs(n_samples=n_samples, n_features=len(self.dim),
                          centers=centers, cluster_std=sd_per_cluster)
        X = np.rint(X).astype(int)
        X = np.mod(X, self.dim)
        unique, counts = np.unique(X, return_counts=True, axis=0)
        conc_org = np.zeros(self.dim)
        for i in range(len(unique)):
            conc_org[unique[i][0], unique[i][1]] += counts[i]

        # conc_org = conc_org * (actual_total_n / n_samples)

        # in biomass:
        conc_org = (conc_org * (actual_total_n / n_samples) *
                    data.loc[org]["max_biomass"])
        return conc_org

    def init_test(self, avg):
        """
        Initializes the grid such that only two cells have positive concentration,
        such that their sum is equal to avg * (product of self.dim).
        :param avg: average concentration of org
        :return: numpy array of size self.dim containing concentrations
        """
        conc_org = np.zeros(self.dim)
        total_conc = avg * np.prod(self.dim)
        rand_x = np.random.randint(self.dim[0], size=2)
        rand_y = np.random.randint(self.dim[1], size=2)
        conc_org[rand_x, rand_y] = total_conc / 2
        return conc_org

    def init_split(self, avg):
        """
        Initializes the grid such that only one side of the grid has
        2 * avg concentration, other half is equal to zero.
        :param avg: average concentration of org
        :return: numpy array of size self.dim containing concentrations
        """
        conc_org = np.zeros(self.dim)
        conc_org[self.dim[0] // 2:, ...] = 2 * avg
        return conc_org

    def init_random(self, org, data):
        """
        Initializes according to lognormal distribution. If organism is a type of
        nematode, it is mixed with Bernoulli, so first is calculated how many zeros
        are in the grid.
        :param org: The organism of which we want to initialize the concentration.
        :param data: The data containing avg, sd, prob_zeros.
        :return: a matrix of concentrations of size self.dim.
        """
        try:
            avg = data.loc[org]['mean']
            sd = data.loc[org].sd
        except KeyError:
            print(org, " is not in the data!")
            exit()

        def solve_params(prob_zeros=0):
            """
            Returns mu and sigma for the lognormal distribution.
            :param prob_zeros: probability that zeros occur in case of nematodes.
            :return: mu and sigma
            """
            # TODO: RETURNS NEGATIVE NUMBERS
            mu = symbols("mu")
            sigma = symbols("sigma")
            expr1 = (1 - prob_zeros) * exp(mu + (sigma ** 2) / 2) - avg
            expr2 = ((1 - prob_zeros) * (exp(sigma ** 2) - 1) *
                     (exp(2 * mu + sigma ** 2)) - (sd ** 2))
            equations = [expr1, expr2]
            sol = solve(equations, mu, sigma, dict=True)
            mu = [s[mu] for s in sol if s[sigma] > 0]
            sigma = [s[sigma] for s in sol if s[sigma] > 0]
            return mu, sigma

        if "nematode" in org:
            prob_zeros = data["prob_zeros"].loc[org]
            total_cells = np.prod(self.dim)
            num_zeros = int(total_cells * prob_zeros)

            num_lognormal = total_cells - num_zeros
            mu, sigma = solve_params(prob_zeros)
            lognormal = np.random.lognormal(mean=mu, sigma=sigma, size=num_lognormal)

            conc_org = np.pad(lognormal, (0, num_zeros))
            np.random.shuffle(conc_org)
            conc_org = np.reshape(conc_org, self.dim)

        else:
            mu, sigma = solve_params()
            conc_org = np.random.lognormal(mean=mu, sigma=sigma, size=self.dim)
        conc_org[conc_org < 0] = 0

        return conc_org

    def init_cells(self, spread_conc, normalize, seed_init):
        """
        initializes the cells in the grid. The initial concentrations are determined
        using the data in data/orgs_per_gram.csv. The initialization depends on the
        variable spread_conc:
        - uniform: uniform between 0 and 2 * avg
        - clusters: clustered initialization
        - random: according to lognormal distribution
        - split: half of grid 2 * avg, other half 0
        - test: only 2 cells with positive concentration
        Finally, the concentrations are normalized such that the sum of the
        concentrations over all cells over all organisms is equal to 1.
        :param spread_conc: method used for initializing the concentrations.
        """
        data = pd.read_csv("data/orgs_per_gram.csv", index_col=0)
        data["mean"] = self.gram_per_cell * data["mean"] * data["max_biomass"]
        data["sd"] = self.gram_per_cell * data["sd"] * data["max_biomass"]

        if seed_init is not None:
            np.random.seed(seed_init)

        concentrations = {}
        for org in self.organisms:
            try:
                avg = data.loc[org]['mean']
                sd = data.loc[org].sd
            except KeyError:
                print(org, " is not in the data!")
                exit()

            if org == "SOM" or org == "prey" or org == "predator":
                conc_org = self.init_uniform(avg)

            # RANDOM INITIALIZATION
            elif spread_conc == "random":
                conc_org = self.init_random(org, data)

            # UNIFORM SPREAD
            elif spread_conc == "uniform":
                conc_org = self.init_uniform(avg)

            # HALF OF GRID WITH 0, OTHER HALF WITH 2 X AVG
            elif spread_conc == "split":
                conc_org = self.init_split(avg)

            # TEST WITH ONLY 2 CELLS WITH POSITIVE CONCENTRATIONS
            elif spread_conc == "test":
                conc_org = self.init_test(avg)

            # BLOBS
            elif spread_conc == "clusters":
                conc_org = self.init_clusters(org, data)

            concentrations[org] = conc_org

        all_conc = np.zeros((len(self.organisms), *self.dim))
        for idx, org in enumerate(self.organisms):
            all_conc[idx] = concentrations[org]

        if normalize:
            total_conc = sum(sum(sum(all_conc)))
            all_conc = all_conc / total_conc

        self.set_all_concentrations(all_conc)
        # print("Initialized grid concentrations successfully.")

    def get_cell(self, loc):
        """
        returns the cell at location loc.
        :param loc: a list or tuple of integers of dimension self.dim.
        :return: an instance of Cell at location loc.
        """
        return self.grid[tuple(loc)]

    def get_concentrations_grid(self, org):
        """
        returns a numpy array of the concentrations of organism org in the entire grid.
        :param org: the organism of which we want the concentrations.
        :return: a numpy array of dimension self.dim, including the concentrations.
        """
        result = np.zeros(self.dim)
        for loc in np.ndindex(tuple(self.dim)):
            result[tuple(loc)] = self.get_cell(loc).concentrations.get(org)
        return result

    def get_all_concentrations(self):
        """
        returns a numpy array of dimension (n_species, *self.dim) that contains the
        concentrations of all the organisms in the entire grid.
        :return: a numpy array of dimension (n_species, *self.dim) that contains the
        concentrations of all organisms.
        """
        n_species = len(self.organisms)
        arr = np.zeros((n_species, *self.dim))
        for idx, org in enumerate(self.organisms):
            for loc in np.ndindex(tuple(self.dim)):
                arr[idx][loc] = self.grid[loc].concentrations.get(org, 0)
        return arr

    def set_all_concentrations(self, new_conc):
        """
        set all concentrations of all species to new_conc.
        :param new_conc: a numpy array of dimension (n_species, *self.dim) that contains
        the concentrations of all species.
        """
        for idx, org in enumerate(self.organisms):
            for loc in np.ndindex(tuple(self.dim)):
                self.grid[loc].concentrations[org] = new_conc[idx][loc]

    def set_concentrations_org(self, org, new_conc):
        """
        set all concentrations of organism org to new_conc.
        :param org: the organism of which we want to set the concentrations.
        :param new_conc: a numpy array of dimension self.dim that contains the
        concentrations of organism org.
        """
        for loc in np.ndindex(tuple(self.dim)):
            self.grid[loc].concentrations[org] = new_conc[loc]

    def copy(self):
        """
        returns a deep copy of the grid.
        :return: a deep copy of the grid.
        """
        return deepcopy(self)
