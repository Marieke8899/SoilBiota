
class Organism:
    def __init__(self, name, dispersal_rate, birth_rate, death_rate, lifespan, biomass,
                 half_sat_constant=0):
        self.name = name
        self.dispersal_rate = dispersal_rate
        self.birth_rate = birth_rate
        self.death_rate = death_rate
        self.growth_rate = birth_rate - death_rate
        self.lifespan = lifespan
        self.biomass = biomass
        self.half_sat_constant = half_sat_constant

