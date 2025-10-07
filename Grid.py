import numpy as np
import pandas as pd
import Cell
from copy import deepcopy
from sklearn.datasets import make_blobs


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
            data = pd.read_csv("data/orgs_per_gram.csv", index_col=0)[["mean", "sd"]]
            data = self.gram_per_cell * data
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
                conc_org = np.random.uniform(low=0, high=2*avg)

            # INITIAL CONCENTRATION WITH ERROR
            elif spread_conc == "random":
                conc_org = np.random.normal(avg, sd, size=self.dim)
                conc_org[conc_org < 0] = 0

            # HALF OF GRID WITH 0, OTHER HALF WITH 2 X AVG
            elif spread_conc == "split":
                conc_org = np.zeros(self.dim)
                conc_org[self.dim[0] // 2:, ...] = 2 * avg

            # BLOBS
            # TODO: figure out values for sd and size of clusters
            elif spread_conc == "clusters":
                total_n = avg * np.prod(self.dim)
                n_per_cluster = []
                centers = []
                low_per_cluster = np.ceil(total_n / 1000)
                high_per_cluster = np.floor(total_n / 500)
                while total_n > 0:
                    low = min(total_n, low_per_cluster)
                    high = min(total_n, high_per_cluster)
                    if low < high:
                        cluster_n = np.random.randint(low=low, high=high)
                    else:
                        cluster_n = int(low)
                    n_per_cluster.append(cluster_n)
                    center = [np.random.randint(0, d) for d in self.dim]
                    centers.append(center)
                    total_n -= cluster_n

                def calc_sd(x):
                    return -0.000013574 * (x ** 2) + 0.0180034 * x + 0.920899

                sd_per_cluster = [calc_sd(x) for x in n_per_cluster]

                X, y = make_blobs(n_samples=n_per_cluster, n_features=self.dim,
                                      centers=centers, cluster_std=sd_per_cluster)
                X = np.rint(X).astype(int)
                X = np.mod(X, self.dim)

                conc_org = np.zeros(self.dim)
                for loc in X:
                    conc_org[loc[0], loc[1]] += 1

            concentrations[org] = conc_org

        all_conc = np.zeros((len(self.organisms), *self.dim))
        for idx, org in enumerate(self.organisms):
            all_conc[idx] = concentrations[org]

        self.set_all_concentrations(all_conc)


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
