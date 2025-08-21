

class Organism:
    def __init__(self, name, dispersal_rate, birth_rate, death_rate):
        self.name = name
        self.dispersal_rate = dispersal_rate
        # self.interaction_matrix = interaction_matrix
        self.birth_rate = birth_rate
        self.death_rate = death_rate

    def get_growth_rate(self):
        return self.birth_rate - self.death_rate
