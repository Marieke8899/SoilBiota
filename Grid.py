import numpy as np
import pandas as pd
import Cell
from copy import deepcopy
from sklearn.datasets import make_blobs
from sympy import symbols, solve, exp
import scipy.stats as stats


class Grid:
    def __init__(self, dim, organisms, gram_per_cell, method_init_conc, spread_conc):
        self.dim = dim
        self.organisms = organisms
        self.gram_per_cell = gram_per_cell
        self.grid = self.init_grid()
        self.init_cells(method_init_conc, spread_conc)

    def init_grid(self):
        grid = {}
        for loc in np.ndindex(tuple(self.dim)):
            conc = {org: 0 for org in self.organisms}
            cell = Cell.Cell(list(loc), concentrations=conc)
            grid[loc] = cell
        return grid

    def init_cells(self, method_init_conc, spread_conc):
        """
        TODO: the for loop over location can be replaced by just sampling a matrix.
        initializes the cells in the grid. The initial concentrations are determined
        using the data in data/orgs_per_gram.csv. The concentrations are determined
        by randomly sampling from a normal distribution with mean and standard deviation,
        which are given in the data.
        :param method_init_conc: if method == "data", we use the data in
        data/orgs_per_gram.csv
        """
        if method_init_conc == "data":
            data = pd.read_csv("data/orgs_per_gram.csv", index_col=0)
            data["mean"] = self.gram_per_cell * data["mean"]
            data["sd"] = self.gram_per_cell * data["sd"]
        else:
            data = None

        concentrations = {}
        for org in self.organisms:
            try:
                avg = data.loc[org]['mean']
                sd = data.loc[org].sd
            except KeyError:
                print(org, " is not in the data!")
                exit()

            if org == "SOM":
                # conc_org = np.zeros(self.dim)
                # rand_x = np.random.randint(self.dim[0], size=10)
                # rand_y = np.random.randint(self.dim[1], size=10)
                # conc_org[rand_x, rand_y] = avg
                conc_org = np.random.uniform(low=0, high=2*avg, size=self.dim)

            # RANDOM INITIALIZATION
            elif spread_conc == "random":
                def solve_params(prob_zeros=0):
                    # TODO: RETURNS NEGATIVE NUMBERS
                    mu = symbols("mu")
                    sigma = symbols("sigma")
                    expr1 = (1 - prob_zeros) * exp(mu + (sigma ** 2) / 2) - avg
                    expr2 = ((1 - prob_zeros) *  (exp(sigma ** 2) - 1) *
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
                    print(mu, sigma)
                    conc_org = np.random.lognormal(mean=mu, sigma=sigma,
                                                    size=self.dim)
                conc_org[conc_org < 0] = 0

            # HALF OF GRID WITH 0, OTHER HALF WITH 2 X AVG
            elif spread_conc == "split":
                conc_org = np.zeros(self.dim)
                conc_org[self.dim[0] // 2:, ...] = 2 * avg

            elif spread_conc == "test":
                conc_org = np.zeros(self.dim)
                rand_x = np.random.randint(self.dim[0], size=2)
                rand_y = np.random.randint(self.dim[1], size=2)
                conc_org[rand_x, rand_y] = avg

            # BLOBS
            # TODO: figure out values for sd and size of clusters
            elif spread_conc == "clusters":
                print("start with clusters for ", org)
                total_n = avg * np.prod(self.dim)
                min_n_cluster = data.loc[org]["min_indiv"]
                max_n_cluster = data.loc[org]["max_indiv"]
                n_clusters = max(1, int(total_n / ((min_n_cluster + max_n_cluster) / 2)))

                n_per_cluster = np.random.uniform(low=min_n_cluster, high=max_n_cluster, size=n_clusters).astype(int)
                centers = [[np.random.randint(0, d) for d in self.dim] for _ in range(n_clusters)]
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
                X, y = make_blobs(n_samples=n_samples, n_features=self.dim,
                                      centers=centers, cluster_std=sd_per_cluster)
                X = np.rint(X).astype(int)
                X = np.mod(X, self.dim)
                unique, counts = np.unique(X, return_counts=True, axis=0)
                conc_org = np.zeros(self.dim)
                for i in range(len(unique)):
                    conc_org[unique[i][0], unique[i][1]] += counts[i]

                conc_org = conc_org * (actual_total_n / n_samples)
                print(f"Number of clusters for {org}: ", len(n_per_cluster))
                print(f"Average size of clusters for {org}: ", np.mean(n_per_cluster))
                print(f"Expected number of organisms for {org}: ", total_n)
                print(f"Total number of organisms for {org}: ", sum(sum(conc_org)))
                print(f"Average sd of clusters for {org}: ", np.mean(sd_per_cluster))
                print("finished clusters for ", org, "\n")
            concentrations[org] = conc_org

        all_conc = np.zeros((len(self.organisms), *self.dim))
        for idx, org in enumerate(self.organisms):
            all_conc[idx] = concentrations[org]

        self.set_all_concentrations(all_conc)
        print("Initialized grid concentrations successfully.")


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
