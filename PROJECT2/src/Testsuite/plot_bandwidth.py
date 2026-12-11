import numpy as np
import matplotlib.pyplot as plt

suffix = "_N1000"

runs_of_interest = [
    "divide_64_evenly",
    "divide_64_sausage",
    "divide_64_worst",
    #"divide_work_24_24_12",
    "divide_96_evenly",
]
names = [
    "64 slab",
    "64 pencil",
    "64 worst",
    #"64 (24, 24, 16)",
    "96 slab"
]
Ps = [64, 64, 64, 96]
COLORS = ['C0', 'C1', 'C2', 'C3']

fig, ax = plt.subplots()

def countbandwidth(df):
    return 4*np.sum(df["mem_ops"]) / 1024**3 / np.max(df["timers"][:, 0])

x_pos = -0.2
for i,run in enumerate(runs_of_interest):
    membands = np.zeros(5, dtype=np.float64)
    for j in range(5):
        df = np.load(f"results/{run}/scaling/disjoint_boundaries/default/N1000_P{Ps[i]}_rep{j}.npz")
        membands[i] = countbandwidth(df)
    memband = np.mean(membands)
    std = np.std(membands)
    ax.hlines(memband + std, i-0.5, i+0.5, colors="black")
    ax.bar(names[i], memband, color = COLORS[i])
    ax.hlines(memband - std, i-0.5, i+0.5, colors="black")
    ax.text(x_pos, memband + 2, f"{memband:.2f}")
    x_pos += 1

ax.set_ylabel("Memory Bandwidth (GB/s)")
ax.tick_params(axis="x", rotation=-25)  # Prevents long run names from overlapping
ax.hlines(8*76.8, 0, 4, color = "Black", linestyles="--", alpha = 0.5)
ax.text(.8, 8*76.8 + 5, f"Theoretical max 4 nodes: {8*75.8} GB/s")
ax.hlines(6*76.8, 3-0.4, 3+0.4, color = "Black", linestyles="--", alpha = 0.5)
ax.text(.8, 6*76.8 + 5, f"Theoretical max 3 nodes: {6*75.8:.2f} GB/s")
fig.savefig("figs/test/memory_bandwidth_with_reorder.png", bbox_inches="tight", dpi = 600)
