import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import scipy.stats as stats




# datasets = ["data/ASV.BacteriaClayfiltGenus.rawcounts.csv",
#             "data/ASV.FungiClayfiltSpecies.rawcounts.csv",
#             "data/ASV.NematodesClayfiltSpecies.rawcounts.csv",
#             "data/ASV.ProtistsClayfiltSpecies.rawcounts.csv"]
# distributions = ["expon", "norm", "gamma", "halfnorm"]
# results = pd.DataFrame(columns=distributions)
#
# for path in datasets:
#     data = pd.read_csv(path, index_col=0)
#     res = pd.DataFrame(np.zeros((len(data), len(distributions))), columns=distributions)
#
#     for i in range(len(data)):
#         x = data.iloc[i]
#         mu, sigma = stats.norm.fit(x)
#         norm = stats.kstest(x, "norm", args=(mu, sigma)).pvalue
#         loc, scale = stats.expon.fit(x)
#         expon = stats.kstest(x, "expon", args=(loc,scale)).pvalue
#         a, loc, scale = stats.gamma.fit(x)
#         gamma = stats.kstest(x, "gamma", args=(a,loc,scale)).pvalue
#         loc, scale = stats.halfnorm.fit(x)
#         halfnorm = stats.kstest(x, "halfnorm", args=(loc, scale)).pvalue
#         res.iloc[i] = [expon, norm, gamma, halfnorm]
#
#     results = pd.concat([results, res], axis=0)
# results.to_csv("results/distribution_fits.csv")





results = pd.read_csv("results/distribution_fits.csv", index_col=0)
print("total number of samples: ", len(results.norm))
cutoff = 0.05
results = results[results > cutoff]
results[results > cutoff] = 1
print(results.sum(axis=0))
