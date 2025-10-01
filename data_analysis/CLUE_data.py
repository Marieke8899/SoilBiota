import matplotlib.pyplot as plt
import pandas as pd

# CLUE TIME SERIES DATA ANALYSIS
data = pd.read_excel("data/CLUE_data/CLUE nematode data for Elisa.xlsx",
                     sheet_name=2, index_col=0)

cols = [col for col in data.columns if "LD1" in col]
for col in cols:
    plt.plot(data[col], label=col)

plt.legend()
# plt.yscale("log")
plt.show()

#
# plt.plot(data)
# # plt.yscale("log")
# plt.show()
