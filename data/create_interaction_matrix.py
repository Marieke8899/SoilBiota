import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

bact = pd.read_csv("ASV.BacteriaClayfiltGenus.rawcounts.csv", index_col=0)
bact = pd.DataFrame(bact.sum(axis=0), columns=["bacteria"]).T
fungi = pd.read_csv("ASV.FungiClayfiltSpecies.rawcounts.csv", index_col=0)
fungi = pd.DataFrame(fungi.sum(axis=0), columns=["fungi"]).T
nematodes = pd.read_csv("ASV.NematodesClayfiltSpecies.rawcounts.csv", index_col=0)
nematodes = pd.DataFrame(nematodes.sum(axis=0), columns=["nematodes"]).T
data = pd.concat([bact, fungi, nematodes], axis=0, join="inner")
data.to_csv("ASV.abundance_data.csv")
data = data.T
groups = list(data.columns)

# print("hi!")
# np.random.seed(42)
# temp = np.random.binomial(18, .2, size=[3, 20])
# data = pd.DataFrame(temp, index=["A", "B", "C"]).T
vals = [100, 1000, 200]
growth_rates = dict(zip(groups, vals))


interaction_matrix = pd.DataFrame(index=groups, columns=groups)

for g in groups:
    U = data.values
    b = -growth_rates[g] * np.ones(len(data))
    print(len(U))
    print(len(b))
    model = LinearRegression(fit_intercept=False)
    model.fit(U, b)

    interaction_matrix.loc[g] = model.coef_

print("Estimated interaction matrix (a_ij):")
print(interaction_matrix)
interaction_matrix.to_csv("interaction_matrix.csv")
