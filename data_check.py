import math

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import scipy.stats as stats


# # ASV ABUNDANCE DATA ANALYSIS WHILE INCLUDING ZEROS
# datasets = ["data/ASV.BacteriaClayfiltGenus.rawcounts.csv",
#             "data/ASV.FungiClayfiltSpecies.rawcounts.csv",
#             "data/ASV.NematodesClayfiltSpecies.rawcounts.csv",
#             "data/ASV.ProtistsClayfiltSpecies.rawcounts.csv"]
# distributions = ["expon", "norm", "gamma", "halfnorm"]
# # distributions = ["expon", "norm", "halfnorm"]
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

# results = pd.read_csv("results/distribution_fits.csv", index_col=0)
# results.reset_index(inplace=True, drop=True)
# cutoff = 0.05
# results = results[results > cutoff]
# results[results > cutoff] = 1
# summed = results.sum(axis=0)
# summed = summed / len(results.expon)
# print(summed)
# print("total number of samples > 50: ", len(results.expon))

# # ASV ABUNDANCE DATA ANALYSIS WHEN REMOVING ZEROS
# datasets = ["data/ASV.BacteriaClayfiltGenus.rawcounts.csv",
#             "data/ASV.FungiClayfiltSpecies.rawcounts.csv",
#             "data/ASV.NematodesClayfiltSpecies.rawcounts.csv",
#             "data/ASV.ProtistsClayfiltSpecies.rawcounts.csv"]
# distributions = ["expon", "norm", "gamma", "halfnorm"]
# # distributions = ["expon", "norm", "halfnorm"]
# results = pd.DataFrame(columns=distributions)
#
# for path in datasets:
#     data = pd.read_csv(path, index_col=0)
#     res = pd.DataFrame(np.zeros((len(data), len(distributions))), columns=distributions)
#
#     for i in range(len(data)):
#         x = data.iloc[i]
#         x = x[x > 0]
#         if len(x) > 50:
#             mu, sigma = stats.norm.fit(x)
#             norm = stats.kstest(x, "norm", args=(mu, sigma)).pvalue
#             loc, scale = stats.expon.fit(x)
#             expon = stats.kstest(x, "expon", args=(loc,scale)).pvalue
#             a, loc, scale = stats.gamma.fit(x)
#             gamma = stats.kstest(x, "gamma", args=(a,loc,scale)).pvalue
#             loc, scale = stats.halfnorm.fit(x)
#             halfnorm = stats.kstest(x, "halfnorm", args=(loc, scale)).pvalue
#             res.iloc[i] = [expon, norm, gamma, halfnorm]
#         else:
#             res.iloc[i] = [None]*4
#         # res.iloc[i] = [expon, norm, halfnorm]
#
#     results = pd.concat([results, res], axis=0)
# results.to_csv("results/distribution_fits_nozeros.csv")

# results = pd.read_csv("results/distribution_fits_nozeros.csv", index_col=0)
# results.dropna(axis=0, inplace=True)
# results.reset_index(inplace=True, drop=True)
# cutoff = 0.05
# results = results[results > cutoff]
# results[results > cutoff] = 1
# summed = results.sum(axis=0)
# summed = summed / len(results.expon)
# print(summed)
# print("total number of samples > 50: ", len(results.expon))
#
# datasets = ["data/ASV.BacteriaClayfiltGenus.rawcounts.csv",
#             "data/ASV.FungiClayfiltSpecies.rawcounts.csv",
#             "data/ASV.NematodesClayfiltSpecies.rawcounts.csv",
#             "data/ASV.ProtistsClayfiltSpecies.rawcounts.csv"]
# fig, axes = plt.subplots(2, 2, figsize=(10, 8))
# axes = axes.flatten()
#
# for i, path in enumerate(datasets):
#     # Load dataset
#     df = pd.read_csv(path, index_col=0)
#
#     # Pick a random row
#     # idx = np.random.choice(df.shape[0])
#     # row = df.iloc[idx]
#
#     # Plot histogram
#     if i == 0:
#         row = df.iloc[130]
#         txt = f"Bacteria, {row.name}"
#     elif i == 1:
#         row = df.iloc[10]
#         txt = f"Fungi, {row.name}"
#     elif i == 2:
#         row = df.iloc[10]
#         txt = f"Nematodes, {row.name}"
#     else:
#         row = df.iloc[10]
#         txt = f"Protists, {row.name}"
#     axes[i].set_title(txt)
#     axes[i].set_title(txt, fontsize=16)
#     axes[i].tick_params(axis='both', labelsize=14)
#     axes[i].hist(row, bins=100)
#
# plt.tight_layout()
# plt.savefig("results/ASV_histograms.png")
# plt.show()
#
#
# datasets = ["data/ASV.BacteriaClayfiltGenus.rawcounts.csv",
#             "data/ASV.FungiClayfiltSpecies.rawcounts.csv",
#             "data/ASV.NematodesClayfiltSpecies.rawcounts.csv",
#             "data/ASV.ProtistsClayfiltSpecies.rawcounts.csv"]
# fig, axes = plt.subplots(2, 2, figsize=(10, 8))
# axes = axes.flatten()
#
# for i, path in enumerate(datasets):
#     # Load dataset
#     df = pd.read_csv(path, index_col=0)
#
#     # Pick a random row
#     # idx = np.random.choice(df.shape[0])
#     # row = df.iloc[idx]
#
#     # Plot histogram
#     if i == 0:
#         row = df.iloc[130]
#         txt = f"Bacteria, {row.name}"
#     elif i == 1:
#         row = df.iloc[10]
#         txt = f"Fungi, {row.name}"
#     elif i == 2:
#         row = df.iloc[10]
#         txt = f"Nematodes, {row.name}"
#     else:
#         row = df.iloc[10]
#         txt = f"Protists, {row.name}"
#     row = row[row > 0]
#     axes[i].set_title(txt)
#     axes[i].set_title(txt, fontsize=16)
#     axes[i].tick_params(axis='both', labelsize=14)
#     axes[i].hist(row, bins=100)
#
# plt.tight_layout()
# plt.savefig("results/ASV_histograms_nonzero.png")
# plt.show()

# datasets = ["data/ASV.BacteriaClayfiltGenus.rawcounts.csv",
#             "data/ASV.FungiClayfiltSpecies.rawcounts.csv",
#             "data/ASV.NematodesClayfiltSpecies.rawcounts.csv",
#             "data/ASV.ProtistsClayfiltSpecies.rawcounts.csv"]
#
# data = pd.read_csv(datasets[1], index_col=0)
# print(data)
# plt.hist(data.iloc[140], bins=100)
# plt.show()

# # ASV ABUNDANCE DATA SUMMED OVER ORGANISMS
# datasets = ["data/ASV.BacteriaClayfiltGenus.rawcounts.csv",
#             "data/ASV.FungiClayfiltSpecies.rawcounts.csv",
#             "data/ASV.NematodesClayfiltSpecies.rawcounts.csv",
#             "data/ASV.ProtistsClayfiltSpecies.rawcounts.csv"]
# distributions = ["expon", "norm", "gamma", "halfnorm"]
# # distributions = ["expon", "norm", "halfnorm"]
# results = {}
#
# for path in datasets:
#     data = pd.read_csv(path, index_col=0)
#     data = data.sum(axis=0)
#     res = pd.DataFrame(np.zeros((1, len(distributions))), columns=distributions)
#
#     x = data
#     mu, sigma = stats.norm.fit(x)
#     norm = stats.kstest(x, "norm", args=(mu, sigma)).pvalue
#
#     loc_e, scale_e = stats.expon.fit(x)
#     expon = stats.kstest(x, "expon", args=(loc_e, scale_e)).pvalue
#
#     a, loc_g, scale_g = stats.gamma.fit(x)
#     gamma = stats.kstest(x, "gamma", args=(a, loc_g, scale_g)).pvalue
#
#     loc_h, scale_h = stats.halfnorm.fit(x)
#     halfnorm = stats.kstest(x, "halfnorm", args=(loc_h, scale_h)).pvalue
#
#     # Histogram (normalized)
#     plt.hist(x, bins=100, density=True, alpha=0.6, color="skyblue", edgecolor="black")
#
#     # X values for PDFs
#     x_vals = np.linspace(min(x), max(x), 1000)
#
#     # Plot PDFs with p-values in legend
#     plt.plot(x_vals, stats.norm.pdf(x_vals, mu, sigma), "r-", lw=1, label="Normal")
#     plt.plot(x_vals, stats.expon.pdf(x_vals, loc=loc_e, scale=scale_e), "g-", lw=1,
#              label="Exponential")
#     plt.plot(x_vals, stats.gamma.pdf(x_vals, a, loc=loc_g, scale=scale_g), "m-", lw=1,
#              label=f"Gamma")
#     plt.plot(x_vals, stats.halfnorm.pdf(x_vals, loc=loc_h, scale=scale_h), "k-", lw=1,
#              label=f"Half-normal")
#
#     # Labels + legend
#     plt.xlabel("Value")
#     plt.ylabel("Density")
#     res = [expon, norm, gamma, halfnorm]
#     results[path] = res
#
#     plt.hist(data, bins=100, density=True)
#     plt.legend()
#     plt.show()
#
# print(distributions)
# for key in results:
#     print(key)
#     print(results[key])


# CLUE TIME SERIES DATA ANALYSIS
data = pd.read_excel("data/CLUE_data/CLUE nematode data for Elisa.xlsx",
                     sheet_name=1, index_col=0)

cols = [col for col in data.columns if "NC1" in col]
for col in cols:
    plt.plot(data[col], label=col)

plt.legend()
plt.yscale("log")
plt.show()



