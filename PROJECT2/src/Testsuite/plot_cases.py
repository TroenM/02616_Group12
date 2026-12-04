"""Compare rank-mapping cases in one figure with three panels.

    python plot_mapping_cases.py [--results ../../results] [--figs ../../results/figs]
                                 [--cases divide_64_evenly_MAXIT_200 divide_64_sausage divide_64_worst]

Each case is a results folder (searched recursively for N*_P*_rep*.npz).
Panels:
    (a) wall time T = max over ranks of total time at P=64 (--wall-P), one bar per case
    (b) speedup S = T(P0)*P0 / T(P) vs P  (same as speedup_<tag>.png in new_plots.py)
    (c) parallel efficiency E = S / P vs P
Output: mapping_cases.png
"""
import argparse
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from new_plots import _plog, _save, load_runs, summarize

N = 1000

DEFAULT_CASES = [f"divide_64_evenly_N{N}", f"divide_64_sausage_N{N}", f"divide_64_worst_N{N}", f"divide_96_evenly_N{N}"]


def _case_label(case):
    return (case.replace("divide_64_", "").replace(f"_N{N}", "")
                .replace("sausage", "Pencil")
                .replace("evenly", "Slab")
                .replace("worst", "Worst")
                .replace("divide_96_Slab", "Slab_96"))


def load_cases(root, cases):
    frames = []
    for case in cases:
        path = os.path.join(root, case)
        runs = load_runs(path)
        if runs.empty:
            print(f"warning: no N*_P*_rep*.npz files under {path}, skipping")
            continue
        s = summarize(runs)   # median over reps; S, E relative to smallest P in this case
        s["case"] = case
        frames.append(s)
    if not frames:
        raise SystemExit("no data found for any case")
    return pd.concat(frames, ignore_index=True)


def plot_mapping_cases(s, figs, cases, wall_P=64):
    cases = [c for c in cases if c in set(s.case)]
    Ps = sorted(s.P.unique())[0:8]
    fig, (a0, a1, a2) = plt.subplots(1, 3, figsize=(14, 3.8))

    # (a) wall time at fixed P: one bar per case
    x = np.arange(len(cases))
    T = [s[(s.case == c) & (s.P == wall_P)]["T"].median() for c in cases]
    x = np.arange(len(cases))
    T, labels = [], []
    for c in cases:
        sc = s[s.case == c]
        P_c = wall_P if not c.startswith("divide_96") else int(sc.P.max())
        T.append(sc[sc.P == P_c]["T"].median())
        labels.append(f"{_case_label(c)}\n(P={P_c})")

    bars = a0.bar(x, T, color=[f"C{i}" for i in range(len(cases))], width=0.6)
    a0.bar_label(bars, fmt="%.2f s", fontsize=10)
    a0.set_xticks(x)
    a0.set_xticklabels(labels)
    a0.set_xlabel("Mapping")
    a0.set_ylabel("wall time T = max over ranks [s]")
    a0.set_title(f"Wall time")
    a0.margins(y=0.15)

    # (b) speedup and (c) efficiency
    for i, case in enumerate(cases[0:3]):
        g = s[s.case == case].sort_values("P")
        lab = _case_label(case)
        a1.plot(g.P, g.S, marker="o", color=f"C{i}", label=lab)
        a2.plot(g.P, g.E, marker="o", color=f"C{i}", label=lab)
    a1.plot(Ps, Ps, ls="--", color="gray", lw=1, label="ideal")
    a2.axhline(1, ls="--", color="gray", lw=1)
    for a in (a1, a2):
        _plog(a, Ps)
        a.set_xlabel("ranks P")
    a1.set_yscale("log", base=2)
    a1.set_ylabel("speedup S = T(P0)·P0 / T(P)")
    a1.set_title("Speedup")
    a2.set_ylabel("parallel efficiency E = S / P")
    a2.set_ylim(0, 1.1)
    a2.set_title("Efficiency")
    a1.legend(fontsize=10)
    a2.legend(fontsize=10)

    Ns = sorted(s.N.unique())
    fig.suptitle(f"Rank mapping comparison (N={', '.join(map(str, Ns))})")
    _save(fig, figs, f"mapping_cases_N{N}.png")


if __name__ == "__main__":
    HERE = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=os.path.join(HERE, "..", "..", "results"),
                    help="folder containing one subfolder per case")
    ap.add_argument("--figs", default=os.path.join(HERE, "..", "..", "results", "figs"))
    ap.add_argument("--cases", nargs="+", default=DEFAULT_CASES)
    ap.add_argument("--wall-P", type=int, default=64, help="P used in the wall-time panel")
    a = ap.parse_args()

    s = load_cases(a.results, a.cases)
    plot_mapping_cases(s, a.figs, a.cases, a.wall_P)
