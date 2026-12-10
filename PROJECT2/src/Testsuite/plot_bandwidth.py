import numpy as np
import matplotlib.pyplot as plt

runs_of_interest = [
    "divide_64_evenly_N1000",
    "divide_64_sausage_N1000",
    "divide_64_worst_N1000",
    "divide_96_evenly_N1000",
]
names = [
    "64 slab",
    "64 pencil",
    "64 worst",
    "96 slab"
]
Ps = [64, 64, 64, 96]

fig, ax = plt.subplots()

def countbandwidth(df):
    return 4*np.sum(df["mem_ops"]) / 1024**3 / np.max(df["timers"][:, 1])

x_pos = -0.2
for i,run in enumerate(runs_of_interest):
    df = np.load(f"results/{run}/scaling/disjoint_boundaries/default/N1000_P{Ps[i]}_rep0.npz")
    memband = countbandwidth(df)
    ax.bar(names[i], memband)
    ax.text(x_pos, memband + 2, f"{memband:.2f}")
    x_pos += 1

ax.set_ylabel("Memory Bandwidth (GB/s)")
ax.tick_params(axis="x", rotation=-25)  # Prevents long run names from overlapping
ax.hlines(8*76.8, 0, 3, color = "Black", linestyles="--", alpha = 0.5)
ax.text(.8, 8*76.8 + 5, f"Theoretical max: {8*75.8} GB/s")
fig.savefig("figs/test/memory_bandwidth.png", bbox_inches="tight", dpi = 600)
