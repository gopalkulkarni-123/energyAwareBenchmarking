#!/usr/bin/env python3
"""Make the paper's data figures from the CSVs in data/<system>/.

usage (from the repo root):
  python3 paper/paperFigs.py [--data data/a100Qwen3_4b] [--out results/paperFigs]

Writes, in --out:
  figA_energy.png   energy per token against the clock, relative to the best lock (Fig. 1)
  figC_shares.png   kernel time and HBM traffic per decode step by kernel group
  fig_bw.png        achieved HBM bandwidth against the clock
  figE_power.png    (a) power and fitted model, (b) fine sweep, (c) level removed
  figF_model.png    model against measurement, training clocks 710 and 1,210 MHz
The roofline figure is made by paper/rooflineFig.py.

Inputs (in --data): decode_metrics.csv, roofline_summary.csv, clock_compare_groups.csv,
micro.csv, micro_fine_r1.csv, micro_fine_r2.csv, micro_fine_r3.csv.
The fitting follows model/fitModel.py: knee from the GEMV sweep, time shape from the
ncu ALL rows, scale c and Ps, k from the training clocks.
"""
import argparse
import csv
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager as fm
from scipy.optimize import curve_fit

FMAX = 1410.0
TRAIN = [710, 1210]          # training clock locks (MHz)
CAP_W = 295.0                # power points at the 300 W limit are left out of the fits
INK, MUTED, GRIDC = "#2b2b29", "#6b6b66", "#e4e3df"
CB = {1: "#2a78d6", 16: "#1a8f63", 32: "#8a5bd6", 64: "#c4501b"}
CG = {"matmul": "#2a78d6", "attention": "#c4501b", "other": "#9c9a92"}


def read(data, name):
    with open(os.path.join(data, name), newline="") as fh:
        return list(csv.DictReader(fh))


def style(ax):
    ax.grid(True, color=GRIDC, lw=0.5)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)


def first_per_clock(rows, key):
    """First value at each actual clock of a microbenchmark column (key_mhz, key_<col>)."""
    d = {}
    for r in rows:
        x = float(r[f"{key[0]}_mhz"])
        if x not in d:
            d[x] = float(r[f"{key[0]}_{key[1]}"])
    x = np.array(sorted(d))
    return x, np.array([d[v] for v in x])


def power_model(f, Ps, k, fv, s):
    return Ps + k * f * (1 + s * np.maximum(0, f - fv) / 1000) ** 2


def two_line_knee(f, p):
    best = None
    for fk in range(960, 1125, 5):
        X = np.column_stack([np.ones_like(f), f, np.maximum(0, f - fk)])
        c, *_ = np.linalg.lstsq(X, p, rcond=None)
        e = ((X @ c - p) ** 2).sum()
        if best is None or e < best[0]:
            best = (e, fk, c)
    return best[1], best[2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/a100Qwen3_4b")
    ap.add_argument("--out", default="results/paperFigs")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    for f_ in fm.findSystemFonts():          # paper font if installed, else matplotlib default
        if "Libertinus" in f_:
            fm.fontManager.addfont(f_)
            plt.rcParams["font.family"] = "Libertinus Sans"
    plt.rcParams.update({"font.size": 8.5, "axes.linewidth": 0.6})

    rows = read(a.data, "decode_metrics.csv")
    micro = read(a.data, "micro.csv")
    fine = [read(a.data, f"micro_fine_r{i}.csv") for i in (1, 2, 3)]
    groups = read(a.data, "clock_compare_groups.csv")
    roof = read(a.data, "roofline_summary.csv")

    # ---------------- knee: GEMV power, coarse sweep outside 900-1155 MHz + fine-sweep medians
    n = min(len(r) for r in fine)
    ff = np.array([float(fine[0][i]["lock_mhz"]) for i in range(n)])
    def fine_med(col):
        return np.array([np.median([float(r[i][col]) for r in fine]) for i in range(n)])
    fg = fine_med("gemv_w")
    cx, cp = first_per_clock(micro, ("gemv", "w"))
    out = (cx < 900) | (cx > 1155)
    gx = np.r_[cx[out], ff]; gw = np.r_[cp[out], fg]
    o = np.argsort(gx); gx, gw = gx[o], gw[o]
    keep = gw < CAP_W
    pg, _ = curve_fit(power_model, gx[keep], gw[keep], p0=(100, 0.15, 1000, 1),
                      bounds=([0, 0, 600, 0], [300, 1, 1300, 20]), maxfev=50000)
    fv, s = pg[2], pg[3]
    V2 = lambda q: (1 + s * np.maximum(0, q - fv) / 1000) ** 2
    knees = {k: two_line_knee(ff, fine_med(f"{k}_w"))[0] for k in ("gemv", "read", "copy")}
    band = (min(knees.values()), fv)          # shaded knee range in Figs. A and F

    # ---------------- Fig A: energy per token against the clock
    fig, ax = plt.subplots(figsize=(4.2, 2.3))
    for B in (1, 16, 32, 64):
        cl = sorted([r for r in rows if int(r["bs"]) == B and r["mode"] == "clock"],
                    key=lambda r: float(r["setting"]))
        x = [float(r["sm_mhz"]) for r in cl]; y = [float(r["j_per_tok"]) for r in cl]
        ax.plot(x, [100 * (v / min(y) - 1) for v in y], "o-", color=CB[B], ms=3, lw=1.1, label=f"B = {B}")
    ax.legend(frameon=False, fontsize=7, loc="upper center")
    ax.axvspan(*band, color="#e9e7e0", lw=0)
    ax.text(sum(band) / 2, 33, "knee", ha="center", fontsize=7, color=MUTED)
    ax.set_xlabel("actual SM clock (MHz)"); ax.set_ylabel("above best lock (%)"); ax.set_ylim(-2, 38)
    style(ax)
    fig.tight_layout(pad=0.3); fig.savefig(os.path.join(a.out, "figA_energy.png"), dpi=300); plt.close(fig)

    # ---------------- Fig C: kernel time and HBM traffic per step by group
    Bs = sorted({int(r["file"].split("bs")[1].split(".")[0]) for r in roof})
    def val(B, g, k):
        return float(next(r for r in roof if r["file"] == f"ncu_bs{B}.csv" and r["group"] == g)[k])
    fig, (A, Bx) = plt.subplots(1, 2, figsize=(6.6, 2.2)); x = np.arange(len(Bs))
    for axx, k, sc, lab in ((A, "t_s", 1e3, "kernel time per step (ms)"), (Bx, "B", 1e-9, "HBM traffic per step (GB)")):
        bot = np.zeros(len(Bs))
        for g in ("matmul", "attention", "other"):
            v = np.array([val(B, g, k) * sc for B in Bs])
            axx.bar(x, v, bottom=bot, color=CG[g], width=0.7, label=g, edgecolor="white", lw=0.8); bot += v
        axx.set_xticks(x); axx.set_xticklabels(Bs); axx.set_xlabel("batch size B"); axx.set_ylabel(lab); style(axx)
    A.legend(frameon=False, fontsize=7, loc="upper left")
    A.set_title("(a) time", loc="left", fontsize=8.5); Bx.set_title("(b) bytes", loc="left", fontsize=8.5)
    fig.tight_layout(pad=0.3); fig.savefig(os.path.join(a.out, "figC_shares.png"), dpi=300); plt.close(fig)

    # ---------------- Fig bw: achieved HBM bandwidth against the clock
    G = [r for r in groups if r["group"] == "ALL"]
    fig, ax = plt.subplots(figsize=(3.33, 1.5))
    for key, ls, name in (("copy", "-", "copy"), ("gemv", "--", "GEMV")):
        x, y = first_per_clock(micro, (key, "val"))
        ax.plot(x, y, ls, color="#6b6b66" if key == "copy" else "#9c9a92", lw=1.2)
        ax.text(x[-1] + 15, y[-1], name, fontsize=7, color=MUTED, va="center")
    for B in (1, 64):
        g = sorted([r for r in G if int(r["bs"]) == B], key=lambda r: float(r["actual_mhz"]))
        x = [float(r["actual_mhz"]) for r in g]; y = [float(r["TBps"]) for r in g]
        ax.plot(x, y, "o-", color=CB[B], ms=3.5, lw=1.2)
        ax.text(x[-1] + 20, y[-1] + (0.05 if B == 64 else -0.05), f"decode, B = {B}", fontsize=7, color=CB[B], va="center")
    ax.axhline(1.695, color="#c8c6bf", lw=0.6, ls=":")
    ax.set_xlim(480, 1640); ax.set_ylim(0, 1.95)
    ax.set_xlabel("actual SM clock (MHz)"); ax.set_ylabel("HBM BW (TB/s)"); style(ax)
    fig.tight_layout(pad=0.2); fig.savefig(os.path.join(a.out, "fig_bw.png"), dpi=400); plt.close(fig)

    # ---------------- model fit for B = 1 and 64 (as in model/fitModel.py)
    grid = np.arange(500, 1400, 5.0); D = {}
    for B in (1, 64):
        g = [r for r in G if int(r["bs"]) == B]
        fa = np.array([float(r["actual_mhz"]) for r in g]); tk = np.array([float(r["t_ms"]) for r in g])
        (a_n, b_n), *_ = np.linalg.lstsq(np.column_stack([np.ones_like(fa), FMAX / fa]), tk, rcond=None)
        sel = sorted([r for r in rows if int(r["bs"]) == B and r["mode"] == "clock"], key=lambda r: float(r["sm_mhz"]))
        L = np.array([float(r["setting"]) for r in sel]); f = np.array([float(r["sm_mhz"]) for r in sel])
        t = np.array([float(r["ms_per_tok"]) * B for r in sel]); P = np.array([float(r["decode_w"]) for r in sel])
        E = np.array([float(r["j_per_tok"]) for r in sel])
        m = np.isin(L, TRAIN); ts = a_n + b_n * FMAX / f; c = np.sum(t[m] * ts[m]) / np.sum(ts[m] ** 2)
        (Ps, k), *_ = np.linalg.lstsq(np.column_stack([np.ones(m.sum()), f[m] * V2(f[m])]), P[m], rcond=None)
        Pm = Ps + k * grid * V2(grid); tm = c * (a_n + b_n * FMAX / grid); Eg = Pm * tm / 1000 / B
        ok = Pm <= 300; fs = grid[ok][np.argmin(Eg[ok])]
        D[B] = dict(f=f, P=P, E=E, m=m, Pm=Pm, Eg=Eg, ok=ok, fs=fs, Ps=Ps, k=k)

    # ---------------- Fig E: power
    fig, (A, Bx, Cx) = plt.subplots(1, 3, figsize=(6.6, 2.2))
    A.plot(gx[keep], gw[keep], "o", ms=2, color="#9c9a92", label="GEMV")
    A.plot(grid, power_model(grid, *pg), "-", color=MUTED, lw=1)
    for B in (1, 64):
        d = D[B]; okm = d["P"] < CAP_W
        A.plot(d["f"][okm], d["P"][okm], "s", ms=3.5, color=CB[B], label=f"decode, B = {B}")
        A.plot(grid[d["ok"]], d["Pm"][d["ok"]], "-", color=CB[B], lw=1)
    A.set_ylim(140, 310); A.set_xlabel("actual SM clock (MHz)"); A.set_ylabel("power (W)")
    A.legend(frameon=False, fontsize=6.5, loc="upper left"); A.set_title("(a) power and fitted model", loc="left", fontsize=8.5)
    for i, r in enumerate(fine):
        Bx.plot([float(q["gemv_mhz"]) for q in r], [float(q["gemv_w"]) for q in r], "o-", ms=2, lw=0.6,
                color=["#c8c6bf", "#9c9a92", "#6b6b66"][i], label=f"pass {i + 1}")
    fk, cc = two_line_knee(ff, fg)
    X = np.column_stack([np.ones_like(ff), ff, np.maximum(0, ff - fk)])
    Bx.plot(ff, X @ cc, "-", color=INK, lw=1.2, label="two-line fit")
    Bx.axvline(fk, color=MUTED, ls=":", lw=0.8); Bx.text(fk + 4, 207, f"{fk} MHz", fontsize=7, color=MUTED)
    Bx.set_xlabel("actual SM clock (MHz)"); Bx.set_ylabel("GEMV power (W)")
    Bx.legend(frameon=False, fontsize=6.5, loc="upper left"); Bx.set_title("(b) fine sweep, 3 passes", loc="left", fontsize=8.5)
    Cx.plot(grid, V2(grid), "-", color=INK, lw=1.2, label="$(V/V_{min})^2$")
    Cx.plot(gx[keep], (gw[keep] - pg[0]) / (pg[1] * gx[keep]), "o", ms=2, color="#9c9a92", label="GEMV")
    for B in (1, 64):
        d = D[B]; okm = d["P"] < CAP_W
        Cx.plot(d["f"][okm], (d["P"][okm] - d["Ps"]) / (d["k"] * d["f"][okm]), "s", ms=3.5, color=CB[B], label=f"decode, B = {B}")
    Cx.axvline(fv, color=MUTED, ls=":", lw=0.8); Cx.set_ylim(0.8, 1.5)
    Cx.set_xlabel("actual SM clock (MHz)"); Cx.set_ylabel("$(P-P_s)/(kf)$")
    Cx.legend(frameon=False, fontsize=6.5, loc="upper left"); Cx.set_title("(c) level removed", loc="left", fontsize=8.5)
    for axx in (A, Bx, Cx):
        style(axx)
    fig.tight_layout(pad=0.3); fig.savefig(os.path.join(a.out, "figE_power.png"), dpi=300); plt.close(fig)

    # ---------------- Fig F: model against measurement
    fig, ax = plt.subplots(1, 2, figsize=(6.0, 2.1))
    for j, B in enumerate((1, 64)):
        d = D[B]; axx = ax[j]
        axx.plot(grid[d["ok"]], d["Eg"][d["ok"]], "-", color=CB[B], lw=1.2, label="model")
        axx.plot(d["f"][~d["m"]], d["E"][~d["m"]], "o", color=INK, ms=3, label="measured, held out")
        axx.plot(d["f"][d["m"]], d["E"][d["m"]], "o", mfc="white", mec=CB[B], mew=1.2, ms=5, label="measured, used for fit")
        axx.axvline(d["fs"], color=CB[B], ls="--", lw=0.8); axx.axvspan(*band, color="#e9e7e0", lw=0)
        axx.set_title(f"B = {B}: predicted f* = {d['fs']:.0f} MHz", loc="left", fontsize=8.5)
        axx.set_xlabel("actual SM clock (MHz)"); axx.set_ylabel("energy per token (J)"); style(axx)
    ax[0].legend(frameon=False, fontsize=6.5, loc="upper center")
    fig.tight_layout(pad=0.3); fig.savefig(os.path.join(a.out, "figF_model.png"), dpi=300); plt.close(fig)

    print(f"fv = {fv:.1f} MHz, s = {s:.3f}, two-line knees {knees}, "
          f"f* = {D[1]['fs']:.0f} (B=1), {D[64]['fs']:.0f} (B=64) MHz")
    print(f"wrote figA_energy.png, figC_shares.png, fig_bw.png, figE_power.png, figF_model.png in {a.out}")


if __name__ == "__main__":
    main()
