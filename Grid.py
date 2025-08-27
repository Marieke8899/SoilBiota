import numpy as np
import pandas as pd
import Cell
from copy import deepcopy


class Grid:
    def __init__(self, dim, organisms, gram_per_cell, method_init_conc):
        self.dim = dim
        self.t = 0
        self.organisms = organisms
        self.gram_per_cell = gram_per_cell
        self.grid = {}
        self.init_cells(method_init_conc)

    def init_cells(self, method_init_conc):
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
        for loc in np.ndindex(tuple(self.dim)):
            if method_init_conc == "data":
                concentrations = {}
                # concentrations = pd.DataFrame(0, columns=["concentration"],
                #                               index=self.organisms)
                for org in self.organisms:
                    try:
                        avg = data.loc[org]['mean']
                        sd = data.loc[org].sd
                        # # INITIAL CONCENTRATION = MEAN
                        # concentrations[org] = avg
                        # INITIAL CONCENTRATION WITH ERROR
                        temp = np.random.normal(avg, sd)
                        if temp < 0:
                            temp = 0
                        concentrations[org] = temp
                    except KeyError:
                        print(org, " is not in the data!")
                        concentrations[org] = np.random.uniform(low=0, high=1000)
            cell = Cell.Cell(list(loc), concentrations=concentrations)
            self.grid[loc] = cell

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

    def copy(self):
        """
        returns a deep copy of the grid.
        :return: a deep copy of the grid.
        """
        return deepcopy(self)
