#!/usr/bin/env python3
"""Compare one profiled decode step across SM clocks, per kernel group and per kernel.

usage: python3 clockCompare.py [results/roofline/clocks/csv] [--out results/roofline/clocks]

Reads ncu_bs<B>_f<F>.csv (ncu raw CSV, base units) for every batch size B and
clock lock F in the folder. For each batch size it prints and saves:
  1. per group (matmul, attention, other) and in total, at each clock:
     time (ms), bytes (GB), bandwidth (TB/s), actual SM clock (MHz),
     and the slowdown against the highest clock
  2. a fit per group: t(f) = a + b * f_top / f   (a: part that does not depend
     on the SM clock, b: part that scales with 1/f; b share = b / (a + b))
  3. the 12 largest kernels by time at the top clock, with their slowdown
Writes clock_compare_groups.csv, clock_compare_kernels.csv and
clock_compare_bs<B>.png (time and bandwidth per group against the clock).
Group rules are the same as in rooflineSummary.py.
"""
import argparse
import csv
import glob
import os
import re

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

M = {"t": "gpu__time_duration.sum", "rd": "dram__bytes_read.sum",
     "wr": "dram__bytes_write.sum", "clk": "gpc__cycles_elapsed.avg.per_second"}
GROUPS = [("attention", ("attn", "attention", "flash", "paged", "unified")),
          ("matmul", ("gemm", "cutlass", "xmma", "gemv", "splitk", "matmul"))]
ORDER = ("matmul", "attention", "other")


def num(s):
    try:
        return float((s or "").replace(",", "").strip())
    except ValueError:
        return float("nan")


def group(name):
    n = name.lower()
    for g, keys in GROUPS:
        if any(k in n for k in keys):
            return g
    return "other"


def short(name, n=60):
    s = name.split("(")[0]
    out, depth = [], 0
    for ch in s:
        if ch == "<":
            depth += 1
            if depth == 1:
                out.append("<...>")
            continue
        if ch == ">":
            depth -= 1
            continue
        if depth == 0:
            out.append(ch)
    s = "".join(out).replace("void ", "").strip()
    return s if len(s) <= n else s[: n - 3] + "..."


def read(path):
    rows = list(csv.reader(open(path, newline="")))
    head, data = rows[0], rows[2:]
    col = {h: i for i, h in enumerate(head)}
    kn = col["Kernel Name"]
    ks = []
    for r in data:
        if len(r) < len(head):
            continue
        t = num(r[col[M["t"]]]) * 1e-9
        b = num(r[col[M["rd"]]]) + num(r[col[M["wr"]]])
        clk = num(r[col[M["clk"]]]) / 1e6 if M["clk"] in col else float("nan")
        ks.append(dict(name=r[kn], group=group(r[kn]), t=t, B=b, clk=clk))
    return ks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", nargs="?", default="results/roofline/clocks/csv")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    out = a.out or os.path.dirname(os.path.normpath(a.folder))
    files = {}
    for p in glob.glob(os.path.join(a.folder, "ncu_bs*_f*.csv")):
        m = re.search(r"ncu_bs(\d+)_f(\d+)\.csv$", p)
        if m:
            files[(int(m.group(1)), int(m.group(2)))] = p
    if not files:
        raise SystemExit(f"no ncu_bs<B>_f<F>.csv files in {a.folder}")

    grows, krows = [], []
    for B in sorted({b for b, _ in files}):
        locks = sorted(f for b, f in files if b == B)
        data = {f: read(files[(B, f)]) for f in locks}
        top = locks[-1]
        print(f"\n===== batch {B} =====")
        print(f"{'group':<10}{'lock':>6}{'actual MHz':>11}{'kernels':>8}{'ms':>9}{'GB':>8}"
              f"{'TB/s':>7}{'slower':>9}")
        fit_pts = {}
        for g in ORDER + ("ALL",):
            for f in locks:
                ks = [k for k in data[f] if g == "ALL" or k["group"] == g]
                t = sum(k["t"] for k in ks)
                b = sum(k["B"] for k in ks)
                w = [(k["clk"], k["t"]) for k in ks if k["clk"] == k["clk"]]
                clk = sum(c * tt for c, tt in w) / sum(tt for _, tt in w) if w else float("nan")
                fit_pts.setdefault(g, []).append((clk, t))
                row = dict(bs=B, group=g, lock_mhz=f, actual_mhz=round(clk), kernels=len(ks),
                           t_ms=round(t * 1e3, 4), GB=round(b / 1e9, 4),
                           TBps=round(b / t / 1e12, 4) if t else 0)
                grows.append(row)
            ttop = [r for r in grows if r["bs"] == B and r["group"] == g and r["lock_mhz"] == top][0]["t_ms"]
            for r in [r for r in grows if r["bs"] == B and r["group"] == g]:
                r["slower_pct"] = round(100 * (r["t_ms"] / ttop - 1), 1)
                print(f"{g:<10}{r['lock_mhz']:6d}{r['actual_mhz']:11d}{r['kernels']:8d}"
                      f"{r['t_ms']:9.3f}{r['GB']:8.3f}{r['TBps']:7.3f}{r['slower_pct']:8.1f}%")
            # fit t = a + b * f_top / f on the actual clocks
            pts = fit_pts[g]
            f_act = np.array([p[0] for p in pts])
            tt = np.array([p[1] for p in pts]) * 1e3
            if np.all(np.isfinite(f_act)) and len(pts) >= 2:
                X = np.column_stack([np.ones_like(f_act), f_act.max() / f_act])
                (ca, cb), *_ = np.linalg.lstsq(X, tt, rcond=None)
                share = cb / (ca + cb) if (ca + cb) else float("nan")
                print(f"{'':<10} fit: t = {ca:.3f} + {cb:.3f} x {f_act.max():.0f}/f ms  "
                      f"(share scaling with 1/f: {100*share:.0f}%)")
                for r in [r for r in grows if r["bs"] == B and r["group"] == g]:
                    r["fit_a_ms"], r["fit_b_ms"], r["b_share"] = round(ca, 4), round(cb, 4), round(share, 3)

        # largest kernels at the top clock, slowdown per kernel name
        agg = {}
        for f in locks:
            for k in data[f]:
                d = agg.setdefault(k["name"], {"group": k["group"]})
                d[f] = d.get(f, 0) + k["t"]
                d[f"B{f}"] = d.get(f"B{f}", 0) + k["B"]
        big = sorted(agg.items(), key=lambda kv: -kv[1].get(top, 0))[:12]
        print(f"\n12 largest kernels at {top} MHz (time per step, slowdown vs {top} MHz):")
        for name, d in big:
            parts = []
            for f in locks:
                t = d.get(f, 0)
                s = 100 * (t / d[top] - 1) if d.get(top) else float("nan")
                bw = d.get(f"B{f}", 0) / t / 1e12 if t else 0
                parts.append(f"{f}: {t*1e3:6.3f} ms {bw:5.2f} TB/s ({s:+5.0f}%)")
                krows.append(dict(bs=B, kernel=short(name), group=d["group"], lock_mhz=f,
                                  t_ms=round(t * 1e3, 4), TBps=round(bw, 4),
                                  slower_pct=round(s, 1), name=name))
            print(f"  {d['group']:<9} {short(name, 45):<45} " + " | ".join(parts))

        # plot: time per group (stacked) and bandwidth per group, against the clock
        ink, muted, grid = "#2b2b29", "#6b6b66", "#e4e3df"
        cols = {"matmul": "#2a78d6", "attention": "#c4501b", "other": "#8a94a6"}
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.2))
        x = np.arange(len(locks))
        bottom = np.zeros(len(locks))
        for g in ORDER:
            ys = np.array([[r for r in grows if r["bs"] == B and r["group"] == g and
                            r["lock_mhz"] == f][0]["t_ms"] for f in locks])
            ax1.bar(x, ys, bottom=bottom, color=cols[g], width=0.6, label=g,
                    edgecolor="white", linewidth=1.5)
            bottom += ys
            bw = [[r for r in grows if r["bs"] == B and r["group"] == g and
                   r["lock_mhz"] == f][0]["TBps"] for f in locks]
            if g != "other":
                ax2.plot(locks, bw, "o-", color=cols[g], linewidth=2, label=g)
        for i, v in enumerate(bottom):
            ax1.text(i, v, f"{v:.2f} ms", ha="center", va="bottom", fontsize=8, color=ink)
        ax1.set_xticks(x)
        ax1.set_xticklabels([f"{f} MHz" for f in locks])
        ax1.set_ylabel("kernel time per decode step (ms)", color=ink)
        ax1.set_title(f"batch {B}: where the extra time goes", loc="left", fontsize=10)
        ax2.axhline(1.695, color=muted, linestyle="--", linewidth=1)
        ax2.text(locks[0], 1.71, "copy roof 1.695 TB/s", fontsize=7, color=muted)
        ax2.set_ylim(0, 2)
        ax2.set_xlabel("SM clock lock (MHz)", color=ink)
        ax2.set_ylabel("achieved HBM bandwidth (TB/s)", color=ink)
        ax2.set_title(f"batch {B}: bandwidth per group", loc="left", fontsize=10)
        for ax in (ax1, ax2):
            ax.grid(True, axis="y", color=grid, linewidth=0.7)
            ax.set_axisbelow(True)
            for sp in ("top", "right"):
                ax.spines[sp].set_visible(False)
            ax.legend(frameon=False, fontsize=8)
        fig.tight_layout()
        fig.savefig(os.path.join(out, f"clock_compare_bs{B}.png"), dpi=150)
        plt.close(fig)

    for name, rows in (("clock_compare_groups.csv", grows), ("clock_compare_kernels.csv", krows)):
        keys = []
        for r in rows:
            keys += [k for k in r if k not in keys]
        with open(os.path.join(out, name), "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=keys)
            w.writeheader()
            w.writerows(rows)
    print(f"\nwrote clock_compare_groups.csv, clock_compare_kernels.csv, clock_compare_bs*.png in {out}")


if __name__ == "__main__":
    main()