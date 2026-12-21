#!/usr/bin/env python3
"""Grey-box energy model E(f) for decode, fitted to the DVFS sweep.

usage: python3 efit.py [results/dvfs/decode_metrics.csv] [--train 510,810,1410] [--out results/dvfs/efit]

Model, per batch size B, with f the ACTUAL SM clock (column sm_mhz):
  step time   t(f) = a + b * (f_peak / f)          [ms]
  power       P(f) = Ps + k * f * V(f)^2           [W]
              V(f) = 1 + s * max(0, f - fv) / 1000  (relative voltage: flat at its
              minimum up to the voltage knee fv, then rising)
  energy      E(f) = P(f) * t(f) / B               [J per token]
a: time that does not depend on the SM clock; b: time that scales with 1/f.
Below the voltage knee, dE/df = 0 gives the closed form
  f* = sqrt(Ps * b * f_peak / (k * a)),   capped at fv.
Two fits per batch size:
  all    : every clock-lock row (checks that the form fits)
  subset : only the clock locks in --train (the real test: predict the rest)
Also a quadratic polynomial E(f) on the same subset as a baseline.
Writes efit_params.csv, efit_predictions.csv and efit_<B>.png per batch size.
"""
import argparse
import csv
import os

import numpy as np
from scipy.optimize import curve_fit

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

F_PEAK = 1410.0


def fit_time(f, t):
    X = np.column_stack([np.ones_like(f), F_PEAK / f])
    (a, b), *_ = np.linalg.lstsq(X, t, rcond=None)
    return a, b


def pwr(f, Ps, k, fv, s):
    return Ps + k * f * (1 + s * np.maximum(0, f - fv) / 1000) ** 2


def fit_power(f, p):
    try:
        (Ps, k, fv, s), _ = curve_fit(pwr, f, p, p0=(100, 0.1, 1000, 1),
                                      bounds=([0, 0, 600, 0], [300, 1, 1300, 20]), maxfev=50000)
    except RuntimeError:
        Ps, k, fv, s = np.nan, np.nan, np.nan, np.nan
    return Ps, k, fv, s


def model(f, a, b, Ps, k, fv, s, B):
    t = a + b * F_PEAK / f
    P = pwr(f, Ps, k, fv, s)
    return P * t / 1000.0 / B, t, P


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("metrics", nargs="?", default="results/dvfs/decode_metrics.csv")
    ap.add_argument("--train", default="510,810,1210,1410",
                    help="clock locks used for the subset fit (at least 4)")
    ap.add_argument("--out", default="results/dvfs/efit")
    a_ = ap.parse_args()
    train = {float(x) for x in a_.train.split(",")}
    os.makedirs(a_.out, exist_ok=True)

    rows = [r for r in csv.DictReader(open(a_.metrics)) if r["mode"] == "clock"]
    caps = [r for r in csv.DictReader(open(a_.metrics)) if r["mode"] == "cap"]
    grid = np.linspace(400, 1400, 1001)
    params, preds = [], []
    print(f"model: t = a + b*1410/f, P = Ps + k*f*V(f)^2 with a voltage knee fv, E = P*t/B; "
          f"subset fit uses locks {sorted(train)}\n")

    for B in sorted({int(r["bs"]) for r in rows}):
        sel = sorted([r for r in rows if int(r["bs"]) == B], key=lambda r: float(r["setting"]))
        f = np.array([float(r["sm_mhz"]) for r in sel])
        t = np.array([float(r["ms_per_tok"]) * B for r in sel])        # step time, ms
        P = np.array([float(r["decode_w"]) for r in sel])
        E = np.array([float(r["j_per_tok"]) for r in sel])
        lock = np.array([float(r["setting"]) for r in sel])
        m = np.isin(lock, list(train))
        best_meas = f[np.argmin(E)]

        fits = {}
        for name, mask in (("all", np.ones_like(m, bool)), ("subset", m)):
            ta, tb = fit_time(f[mask], t[mask])
            Ps, k, fv, sv = fit_power(f[mask], P[mask])
            Eg, tg, Pg = model(grid, ta, tb, Ps, k, fv, sv, B)
            Ep, tp, Pp = model(f, ta, tb, Ps, k, fv, sv, B)
            fstar = grid[np.argmin(Eg)]
            f_closed = min(np.sqrt(Ps * tb * F_PEAK / (k * ta)), fv)
            err = 100 * (Ep - E) / E
            held = ~mask
            fits[name] = (ta, tb, Ps, k, fv, sv, Eg, fstar)
            params.append(dict(bs=B, fit=name, a_ms=round(ta, 4), b_ms=round(tb, 4),
                               b_share_at_peak=round(tb / (ta + tb), 3), Ps_W=round(Ps, 1),
                               k_W_per_MHz=round(k, 4), f_knee_MHz=round(fv), s=round(sv, 3),
                               f_star_pred=round(fstar), f_star_closed=round(f_closed),
                               f_best_measured=round(best_meas),
                               max_abs_err_pct=round(float(np.max(np.abs(err))), 2),
                               max_abs_err_heldout_pct=round(float(np.max(np.abs(err[held]))), 2)
                               if held.any() else ""))
            for i in range(len(f)):
                preds.append(dict(bs=B, fit=name, lock=lock[i], f=f[i], used=bool(mask[i]),
                                  E_meas=E[i], E_pred=round(float(Ep[i]), 4),
                                  err_pct=round(float(err[i]), 2),
                                  t_meas=round(t[i], 3), t_pred=round(float(tp[i]), 3),
                                  P_meas=P[i], P_pred=round(float(Pp[i]), 1)))

        # polynomial baseline on the subset: quadratic in f
        co = np.polyfit(f[m], E[m], 2)
        Epoly = np.polyval(co, grid)
        f_poly = grid[np.argmin(Epoly)]
        errp = 100 * (np.polyval(co, f) - E) / E
        params.append(dict(bs=B, fit="poly2_subset", f_star_pred=round(f_poly),
                           f_best_measured=round(best_meas),
                           max_abs_err_pct=round(float(np.max(np.abs(errp))), 2),
                           max_abs_err_heldout_pct=round(float(np.max(np.abs(errp[~m]))), 2)))

        pa, ps = params[-3], params[-2]
        print(f"batch {B}: measured best {best_meas:.0f} MHz | "
              f"model(all) f*={pa['f_star_pred']} MHz (closed form {pa['f_star_closed']}), "
              f"a={pa['a_ms']:.2f} ms, b={pa['b_ms']:.2f} ms (b share {100*pa['b_share_at_peak']:.0f}%), "
              f"Ps={pa['Ps_W']} W, k={pa['k_W_per_MHz']} W/MHz, knee={pa['f_knee_MHz']} MHz, "
              f"max err {pa['max_abs_err_pct']}% | "
              f"model(subset) f*={ps['f_star_pred']} MHz, held-out err {ps['max_abs_err_heldout_pct']}% | "
              f"poly2(subset) f*={f_poly:.0f} MHz, held-out err {params[-1]['max_abs_err_heldout_pct']}%")

        # plot: three panels, same x axis
        ink, muted, grid_c, blue, orange, green = "#2b2b29", "#6b6b66", "#e4e3df", "#2a78d6", "#c4501b", "#1a8f63"
        fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
        ta, tb, Ps, k, fv, sv, Eg, fstar = fits["all"]
        _, tg, Pg = model(grid, ta, tb, Ps, k, fv, sv, B)
        sa, sb, sPs, sk, sfv, ssv, Egs, fstars = fits["subset"]
        _, tgs, Pgs = model(grid, sa, sb, sPs, sk, sfv, ssv, B)
        for ax, ym, yg, ygs, lab in ((axes[0], t, tg, tgs, "step time (ms)"),
                                     (axes[1], P, Pg, Pgs, "decode power (W)"),
                                     (axes[2], E, Eg, Egs, "energy per token (J)")):
            ax.plot(grid, yg, color=blue, linewidth=2, label="model, fit on all locks")
            ax.plot(grid, ygs, color=orange, linewidth=1.5, linestyle="--",
                    label=f"model, fit on {len(train)} locks")
            ax.scatter(f[~m], ym[~m], color=ink, s=30, zorder=3, label="measured")
            ax.scatter(f[m], ym[m], facecolor="white", edgecolor=ink, s=60, zorder=4,
                       label="measured, used in subset fit")
            ax.set_xlabel("actual SM clock (MHz)", color=ink)
            ax.set_ylabel(lab, color=ink)
            ax.grid(True, color=grid_c, linewidth=0.7)
            for sp in ("top", "right"):
                ax.spines[sp].set_visible(False)
        axes[2].plot(grid, Epoly, color=green, linewidth=1, linestyle=":", label="quadratic, same locks")
        for x, col in ((best_meas, ink), (fstar, blue), (fstars, orange)):
            axes[2].axvline(x, color=col, linewidth=0.8, linestyle=":")
        axes[1].axvline(fv, color=muted, linewidth=0.8, linestyle=":")
        axes[1].text(fv, axes[1].get_ylim()[1], f" voltage knee {fv:.0f} MHz", fontsize=7,
                     color=muted, va="top")
        axes[2].legend(frameon=False, fontsize=7, loc="upper center")
        fig.suptitle(f"Qwen3-4B decode, batch {B}: measured best {best_meas:.0f} MHz, "
                     f"model {fstar:.0f} MHz (all locks), {fstars:.0f} MHz ({len(train)} locks)",
                     color=ink, fontsize=10, x=0.01, ha="left")
        fig.tight_layout()
        fig.savefig(os.path.join(a_.out, f"efit_bs{B}.png"), dpi=140)
        plt.close(fig)

    for name, data in (("efit_params.csv", params), ("efit_predictions.csv", preds)):
        keys = []
        for d in data:
            keys += [k for k in d if k not in keys]
        with open(os.path.join(a_.out, name), "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=keys)
            w.writeheader()
            w.writerows(data)
    print(f"\nwrote efit_params.csv, efit_predictions.csv, efit_bs*.png in {a_.out}")


if __name__ == "__main__":
    main()
