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
                        concentrations[org] = np.random.normal(avg, sd)
                    except KeyError:
                        print(org, " is not in the data!")
                        concentrations[org] = np.random.uniform(low=0, high=1000)
            cell = Cell.Cell(list(loc), concentrations=concentrations)
            self.grid[loc] = cell

    def get_cell(self, loc):
        return self.grid[tuple(loc)]

    def get_concentrations_grid(self, org):
        result = np.zeros(self.dim)
        for loc in np.ndindex(tuple(self.dim)):
            result[tuple(loc)] = self.get_cell(loc).concentrations.get(org)
        return result

    def get_all_concentrations(self):
        n_species = len(self.organisms)
        arr = np.zeros((n_species, *self.dim))
        for idx, org in enumerate(self.organisms):
            for loc in np.ndindex(tuple(self.dim)):
                arr[idx][loc] = self.grid[loc].concentrations.get(org, 0)
        return arr

    def set_all_concentrations(self, arr):
        for idx, org in enumerate(self.organisms):
            for loc in np.ndindex(tuple(self.dim)):
                self.grid[loc].concentrations[org] = arr[idx][loc]

    def copy(self):
        return deepcopy(self)

# grid = Grid(dim=[10, 10, 10], organisms=['nematodes_root', 'mites_fungi'],
#             gram_per_cell=1)
# print(grid.get_cell((0,0,0)).concentrations)
