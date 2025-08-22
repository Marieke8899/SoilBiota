
class Organism:
    def __init__(self, name, dispersal_rate, birth_rate, death_rate):
        self.name = name
        self.dispersal_rate = dispersal_rate
        self.birth_rate = birth_rate
        self.death_rate = death_rate
        self.growth_rate = birth_rate - death_rate

