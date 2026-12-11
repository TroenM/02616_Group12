import numpy as np
import matplotlib.pyplot as plt

runs_of_interest = [
    "divide_64_evenly_N1000",
    "divide_64_sausage_N1000",
    "divide_64_worst_N1000",
    "divide_work_24_24_12",
    "divide_96_evenly_N1000",
]
names = [
    "64 slab",
    "64 pencil",
    "64 worst",
    "64 (24, 24, 16)",
    "96 slab"
]
Ps = [64, 64, 64, 64, 96]
COLORS = ['C0', 'C1', 'C2', 'C4', 'C3']

fig, ax = plt.subplots()

def countbandwidth(df):
    return 4*np.sum(df["mem_ops"]) / 1024**3 / np.max(df["timers"][:, 0])

x_pos = -0.2
for i,run in enumerate(runs_of_interest):
    df = np.load(f"results/{run}/scaling/disjoint_boundaries/default/N1000_P{Ps[i]}_rep0.npz")
    memband = countbandwidth(df)
    ax.bar(names[i], memband, color = COLORS[i])
    ax.text(x_pos, memband + 2, f"{memband:.2f}")
    x_pos += 1

ax.set_ylabel("Memory Bandwidth (GB/s)")
ax.tick_params(axis="x", rotation=-25)  # Prevents long run names from overlapping
ax.hlines(8*76.8, 0, 4, color = "Black", linestyles="--", alpha = 0.5)
ax.text(.8, 8*76.8 + 5, f"Theoretical max 4 nodes: {8*75.8} GB/s")
ax.hlines(6*76.8, 3-0.4, 3+0.4, color = "Black", linestyles="--", alpha = 0.5)
ax.text(.8, 6*76.8 + 5, f"Theoretical max 3 nodes: {6*75.8:.2f} GB/s")
fig.savefig("figs/test/memory_bandwidth.png", bbox_inches="tight", dpi = 600)
