#!/usr/bin/env python3
"""Roofline figure for the paper (fig_roofline.png).

usage: python3 rooflineFig.py [path/to/roofline_summary.csv]

Input: roofline_summary.csv (Nsight Compute, one decode step, default clock).
Columns used: file (ncu_bs<B>.csv), group, t_s (s), B (HBM bytes), F (executed FLOPs).
Roofs: HBM 1.695 TB/s, compute 232.8 TFLOP/s at 1,410 MHz (microbenchmark medians).
The compute roof scales with the SM clock: 232.8 * f / 1410.
"""
import csv
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BW = 1.695          # TB/s
PEAK = 232.8        # TFLOP/s at 1,410 MHz
FMAX = 1410.0
BATCHES = [1, 16, 32, 64]
GROUPS = {"ALL": ("Whole decode step", "#257de0", "o")}
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"

path = sys.argv[1] if len(sys.argv) > 1 else "roofline_summary.csv"
rows = list(csv.DictReader(open(path)))

fig, ax = plt.subplots(figsize=(4.2, 3.0), dpi=200)
I = np.logspace(1, 3, 400)
for f, ls, lab in [(FMAX, "-", "1,410 MHz"), (606, "--", "606 MHz"), (510, ":", "510 MHz")]:
    roof = np.minimum(PEAK * f / FMAX, BW * I)
    ax.plot(I, roof, color=INK if f == FMAX else INK2, lw=1.4, ls=ls)
    y = PEAK * f / FMAX
    ax.text(900, y * (1.06 if f != 510 else 0.92), lab, ha="right", va="bottom" if f != 510 else "top", fontsize=7, color=INK2)
ridge = PEAK / BW
ax.axvline(ridge, color=GRID, lw=1, zorder=0)
ax.text(ridge * 1.05, 6, f"ridge {ridge:.0f} FLOP/B", fontsize=7, color=INK2, rotation=90, va="bottom")

for g, (name, col, mk) in GROUPS.items():
    xs, ys = [], []
    for B in BATCHES:
        r = next(r for r in rows if r["file"] == f"ncu_bs{B}.csv" and r["group"] == g)
        F, nbytes, t = float(r["F"]), float(r["B"]), float(r["t_s"])
        xs.append(F / nbytes); ys.append(F / t / 1e12)
    ax.scatter(xs, ys, s=28, color=col, marker=mk, edgecolor="white", linewidth=1, zorder=3, label=name)
    ax.annotate("measured, B = 1, 16, 32, 64\n(default clock)", (xs[0], ys[0]), xytext=(170, 28),
                textcoords="data", fontsize=7, color=INK2, ha="left",
                arrowprops=dict(arrowstyle="-", color=INK2, lw=0.8))

ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xlim(10, 1000); ax.set_ylim(5, 400)
ax.set_xlabel("Arithmetic intensity (executed FLOP per HBM byte)", fontsize=8, color=INK)
ax.set_ylabel("Performance (TFLOP/s)", fontsize=8, color=INK)
ax.tick_params(labelsize=7, colors=INK2)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
for s in ("left", "bottom"):
    ax.spines[s].set_color(INK2)
ax.grid(True, which="major", color=GRID, lw=0.6)
fig.tight_layout()
fig.savefig("fig_roofline.png")
print("wrote fig_roofline.png")
