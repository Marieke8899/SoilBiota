

class Cell:
    def __init__(self, loc, concentrations):
        self.loc = loc
        self.concentrations = concentrations

    def get_concentration(self, org):
        return self.concentrations.get(org)

    def get_all_concentrations(self):
        return list(self.concentrations.values())

    def update_concentration(self, org, conc_new):
        self.concentrations[org] = conc_new

    def update_cell(self, conc_new):
        for org in self.concentrations.keys():
            self.concentrations[org] = conc_new[org]