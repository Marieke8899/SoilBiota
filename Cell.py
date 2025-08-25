
class Cell:
    def __init__(self, loc, concentrations):
        self.loc = loc
        self.concentrations = concentrations

    def get_concentration(self, org):
        """
        returns the concentration in this cell of organism org.
        :param org: the name of the organism
        :return: the concentration of the organism
        """
        return self.concentrations.get(org)

    def get_all_concentrations(self):
        """
        returns a list of the concentrations of all organisms in this cell.
        :return: a list of the concentrations.
        """
        return list(self.concentrations.values())

    def update_concentration(self, org, conc_new):
        """
        updates the concentration in this cell of organism org to conc_new.
        :param org: the organism of which we want to update the concentration
        :param conc_new: the value of the new concentration
        """
        self.concentrations[org] = conc_new

    def update_cell(self, conc_new):
        """
        updates the concentrations in this cell of all organisms to conc_new.
        :param conc_new: the values of the new concentrations
        """
        for org in self.concentrations.keys():
            self.concentrations[org] = conc_new[org]