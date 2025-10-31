import math

import matplotlib
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import scipy.stats as stats
import plotly.graph_objects as go
from ipywidgets import widgets, VBox
import warnings
from scipy.stats._continuous_distns import FitDataError

warnings.filterwarnings("ignore", category=np.VisibleDeprecationWarning)

# datasets = ["../data/ASV.BacteriaClayfiltGenus.rawcounts.csv",
#             "../data/ASV.FungiClayfiltSpecies.rawcounts.csv",
#             "../data/ASV.NematodesClayfiltSpecies.rawcounts.csv"]
# distributions = ["expon", "norm", "gamma", "halfnorm"]
#
# # ASV ABUNDANCE DATA ANALYSIS WHILE INCLUDING ZEROS
# results = pd.DataFrame(columns=distributions)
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
#     results = pd.concat([results, res], axis=0)
# results.to_csv("../results/distribution_fits.csv")
#
# results = pd.read_csv("../results/distribution_fits.csv", index_col=0)
# results.reset_index(inplace=True, drop=True)
# cutoff = 0.05
# results = results[results > cutoff]
# results[results > cutoff] = 1
# summed = results.sum(axis=0)
# summed = summed / len(results.expon)
# print(summed)
# print("total number of samples > 50: ", len(results.expon))
#
# # ASV ABUNDANCE DATA ANALYSIS WHEN REMOVING ZEROS
# results = pd.DataFrame(columns=distributions)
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
#     results = pd.concat([results, res], axis=0)
# results.to_csv("../results/distribution_fits_nozeros.csv")
#
# results = pd.read_csv("../results/distribution_fits_nozeros.csv", index_col=0)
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
# # ASV ABUNDANCE DATA HISTOGRAMS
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
#     else:
#         row = df.iloc[10]
#         txt = f"Nematodes, {row.name}"
#     axes[i].set_title(txt)
#     axes[i].set_title(txt, fontsize=16)
#     axes[i].tick_params(axis='both', labelsize=14)
#     axes[i].hist(row, bins=100)
#
# plt.tight_layout()
# plt.savefig("../results/ASV_histograms.png")
# plt.show()
#
# # ASV ABUNDANCE DATA HISTOGRAMS WITHOUT ZEROS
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
#     else:
#         row = df.iloc[10]
#         txt = f"Nematodes, {row.name}"
#     row = row[row > 0]
#     axes[i].set_title(txt)
#     axes[i].set_title(txt, fontsize=16)
#     axes[i].tick_params(axis='both', labelsize=14)
#     axes[i].hist(row, bins=100)
#
# plt.tight_layout()
# plt.savefig("../results/ASV_histograms_nonzero.png")
# plt.show()
#
# # ASV ABUNDANCE DATA SUMMED OVER ORGANISMS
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


datasets = ["../data/ASV.BacteriaClayfiltGenus.rawcounts.csv",
            "../data/ASV.FungiClayfiltSpecies.rawcounts.csv",
            "../data/ASV.NematodesClayfiltSpecies.rawcounts.csv"]

all_results_pvals = {}
all_results_args = {}
top_n = 10
for path in datasets:
    group = path.split(".")[3].split("Clay")[0]
    data = pd.read_csv(path, index_col=0)
    distributions = ["expon", "norm", "gamma", "halfnorm", "lognorm"]
    if group != "Nematodes":
        data_summed = data.sum(axis=0)
        data_normalized = data.div(data_summed, axis=1)
        data_normalized["total_abundance"] = data_normalized.sum(axis=1)
        data_normalized = data_normalized.sort_values("total_abundance", ascending=False)\
                        .drop("total_abundance", axis=1)
        data_normalized = data_normalized.iloc[:top_n]
        runs = 1
    else:
        data["total_abundance"] = data.sum(axis=1)
        data_normalized = data.sort_values("total_abundance", ascending=False)\
                        .drop("total_abundance", axis=1)
        to_keep = ["Chromadorea_X_sp.", "Acrobeloides_cf.",     # bacterivores
                   "Filenchus_sp.", "Aphelenchoides_sp.",       # fungivores
                   "Pratylenchus_thornei", "Helicotylenchus_vulgaris",  # root feeding
                   "Pristionchus_lheritieri", "Paractinolaimus_macrolaimus"]    # omnivores
        data_normalized = data_normalized[data_normalized.index.isin(to_keep)]
        runs = 2

        # plot histograms for nematodes
        fig, axes = plt.subplots(2, 4, figsize=(15, 7.5))
        axes = axes.flatten()

        for i, (idx, row) in enumerate(data_normalized.iterrows()):
            ax = axes[i]
            ax.hist(row.values, bins=50, color='steelblue', edgecolor='black', alpha=0.7)
            ax.set_title(idx)
            ax.set_xlabel("Abundance")
            ax.set_ylabel("Frequency")

        # hide any unused subplots (if you have fewer than 8)
        for j in range(len(data_normalized), len(axes)):
            fig.delaxes(axes[j])

        plt.tight_layout()
        plt.savefig("../results/ASV_histograms_nematodes.png".format(group))
        plt.show()

        # plot histograms without zeros
        fig, axes = plt.subplots(2, 4, figsize=(15, 7.5))
        axes = axes.flatten()

        for i, (idx, row) in enumerate(data_normalized.iterrows()):
            ax = axes[i]
            row = row[row > 0]
            ax.hist(row.values, bins=40, color='steelblue', edgecolor='black', alpha=0.7)
            ax.set_title(idx)
            ax.set_xlabel("Relative abundance")
            ax.set_ylabel("Frequency")

        # hide any unused subplots (if you have fewer than 8)
        for j in range(len(data_normalized), len(axes)):
            fig.delaxes(axes[j])

        plt.tight_layout()
        plt.savefig("../results/ASV_histograms_nematodes_withoutzeros.png".format(group))
        plt.show()

    while runs > 0:
        num_rows = data_normalized.shape[0]
        res = pd.DataFrame(np.zeros((num_rows, len(distributions))), columns=distributions)
        res_args = pd.DataFrame(columns=distributions, index=range(num_rows), dtype=object)
        indices = data_normalized.index

        for i in range(num_rows):
            x = data_normalized.iloc[i]
            if group == "Nematodes_Bernoulli":
                print(f"Number of zeros for {data_normalized.index[i]}: \n\t\t\t\t\t\t\t\t"
                      f"{len(x[x == 0])/len(x) * 100}% of samples")
                x = x[x > 0]
                group = "Nematodes_Bernoulli"
            mu, sigma = stats.norm.fit(x)
            args_norm = [mu, sigma]
            norm = stats.kstest(x, "norm", args=(mu, sigma)).pvalue
            loc, scale = stats.expon.fit(x)
            args_expon = [loc, scale]
            expon = stats.kstest(x, "expon", args=(loc,scale)).pvalue
            a, loc, scale = stats.gamma.fit(x)
            args_gamma = [a, loc, scale]
            gamma = stats.kstest(x, "gamma", args=(a,loc,scale)).pvalue
            loc, scale = stats.halfnorm.fit(x)
            args_halfnorm = [loc, scale]
            halfnorm = stats.kstest(x, "halfnorm", args=(loc, scale)).pvalue
            shape, loc, scale = stats.lognorm.fit(x)
            args_lognorm = [shape, loc, scale]
            lognorm = stats.kstest(x, "lognorm", args=(shape, loc, scale)).pvalue
            res.iloc[i] = [expon, norm, gamma, halfnorm, lognorm]
            res_args.iloc[i] = [args_expon, args_norm, args_gamma, args_halfnorm, args_lognorm]
        res.index = indices
        res_args.index = indices
        all_results_pvals[group] = res
        all_results_args[group] = res_args

        runs -= 1
        if runs == 1:
            group = "Nematodes_Bernoulli"

for group in all_results_pvals:
    print("Results for group:", group)
    pd.set_option('display.width', 900)
    with pd.option_context('display.max_rows', None, 'display.max_columns',
                           None):
        print(res)
        print(res_args.lognorm)
        def color_pvals(val):
            if val < 0.05:
                return r"\textcolor{red}{" + f"{val:.2f}" + "}"
            else:
                return f"{val:.2f}"
        res_colored = res.applymap(color_pvals)

        def clean_label(label):
            # Replace underscores with spaces
            label = label.replace("_", " ")
            # Keep only first two "words" (split by space)
            parts = label.split()
            return " ".join(parts[:2])
        res_colored.index = res_colored.index.map(clean_label)

        print(res_colored.to_latex(index=True, escape=False))
    print()

for group in all_results_args:
    df = all_results_args[group]
    for col in df.columns:
        for idx in df.index:
            try:
                df[col].at[idx] = [round(arg, 2) for arg in df[col].at[idx]]
            except TypeError:
                print(f"Could not round args for {idx} in {col} of group {group}")
    if group != "Nematodes" and group != "Nematodes_Bernoulli":
        df["Group"] = group
    else:
        for idx in df.index:
            if idx == "Chromadorea_X_sp." or idx == "Acrobeloides_cf.":
                df.at[idx, "Group"] = group + "_bacterivore"
            elif idx == "Filenchus_sp." or idx == "Aphelenchoides_sp.":
                df.at[idx, "Group"] = group + "_omnivore"
            elif idx == "Pratylenchus_thornei" or idx == "Pristionchus_lheritieri":
                df.at[idx, "Group"] = group + "_fungivore"
            elif idx == "Helicotylenchus_vulgaris" or idx == "Paractinolaimus_macrolaimus":
                df.at[idx, "Group"] = group + "_root_feeder"

all_results_args = pd.concat([all_results_args[group] for group in all_results_args.keys()])
all_results_args.to_csv("../results/ASV_fitted_arguments.csv")

args_lognorm = all_results_args.drop(["expon", "norm", "gamma", "halfnorm"], axis=1)
args_lognorm[['shape', 'loc', 'scale']] = pd.DataFrame(args_lognorm.lognorm.tolist(),
                                                       index= args_lognorm.index)
args_lognorm = args_lognorm.drop("lognorm", axis=1)
args_lognorm = args_lognorm[~args_lognorm.Group.isin(['Nematodes_bacterivore',
                                                      'Nematodes_fungivore',
                                                      'Nematodes_omnivore',
                                                      'Nematodes_root_feeder'])]
args_lognorm.to_csv("../results/ASV_fitted_arguments_lognorm.csv")
args_lognorm_means = args_lognorm.groupby('Group').mean()
print(args_lognorm_means)
args_lognorm_means.to_csv("../results/ASV_fitted_lognorm_arguments_means.csv", float_format="%.6f")

# plot all nematodes






# import streamlit as st
# import numpy as np
# import plotly.graph_objects as go
# from scipy import stats
#
# st.set_page_config(page_title="Abundance Distribution Fits", layout="centered")
# st.title("🧬 Species Abundance Distributions with Fitted Curves")
#
# res = all_results_pvals["Bacteria"]
# res_args = all_results_args["Bacteria"]
# data = pd.read_csv("../data/ASV.NematodesClayfiltSpecies.rawcounts.csv", index_col=0)
# data["total_abundance"] = data.sum(axis=1)
# data_normalized = data.sort_values("total_abundance", ascending=False).drop("total_abundance", axis=1)
#
# n_rows_to_plot = len(res)
# species_names = data_normalized.index[:n_rows_to_plot]
#
# # --- Select species ---
# current_index = st.number_input(
#     "Select species index",
#     min_value=0,
#     max_value=n_rows_to_plot - 1,
#     step=1,
#     value=0,
#     format="%d"
# )
#
# species = species_names[current_index]
# x = data_normalized.iloc[current_index].values
#
# # --- Plot histogram ---
# hist_y, hist_x = np.histogram(x, bins=30, density=True)
# x_mid = (hist_x[:-1] + hist_x[1:]) / 2
#
# fig = go.Figure()
# fig.add_trace(go.Bar(
#     x=x_mid,
#     y=hist_y,
#     name="Data (Histogram)",
#     opacity=0.5
# ))
#
# # --- Overlay fitted distributions ---
# x_line = np.linspace(x.min(), x.max(), 200)
# dist_map = {
#     "expon": stats.expon,
#     "norm": stats.norm,
#     "gamma": stats.gamma,
#     "halfnorm": stats.halfnorm,
#     "lognorm": stats.lognorm
# }
#
# for dist_name in ["expon", "norm", "gamma", "halfnorm", "lognorm"]:
#     args = res_args.iloc[current_index][dist_name]
#     pval = res.iloc[current_index][dist_name]
#
#     # Skip if missing or malformed
#     if not isinstance(args, (list, np.ndarray)):
#         continue
#
#     dist = dist_map[dist_name]
#     pdf = dist.pdf(x_line, *args)
#
#     fig.add_trace(go.Scatter(
#         x=x_line,
#         y=pdf,
#         mode="lines",
#         name=f"{dist_name} (p={pval:.3f})",
#         line=dict(width=2)
#     ))
#
# # --- Layout ---
# fig.update_layout(
#     title=f"Species: {species} ({current_index + 1}/{n_rows_to_plot})",
#     xaxis_title="Relative Abundance",
#     yaxis_title="Density",
#     legend_title="Fitted Distributions",
#     bargap=0.05
# )
#
# st.plotly_chart(fig, use_container_width=True)
#
# # --- Navigation buttons ---
# col1, col2 = st.columns([1, 1])
# with col1:
#     if st.button("← Previous"):
#         st.session_state["idx"] = (current_index - 1) % n_rows_to_plot
#         st.experimental_rerun()
# with col2:
#     if st.button("Next →"):
#         st.session_state["idx"] = (current_index + 1) % n_rows_to_plot
#         st.experimental_rerun()