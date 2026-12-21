#!/usr/bin/env python3
"""Fit the decode energy model and predict the energy-optimal SM clock f*.

usage:
  python3 fitModel.py [--data DIR] [--bs 1,64] [--train 710,1210 | all | uncapped | loo]

Inputs (all in --data, default: current folder):
  decode_metrics.csv          energy sweep (dvfs_probe): bs, mode, setting, sm_mhz,
                              ms_per_tok, decode_w, j_per_tok
  clock_compare_groups.csv    ncu step time at 3 clocks (clockCompare.py), rows group=ALL
  micro.csv                   coarse microbenchmark power sweep (clockSweepMicro.py)
  micro_fine_r1..3.csv        fine power sweeps, 900 to 1,150 MHz, 3 passes

Model:
  t(f) = a + b * fmax / f                      step time, fmax = 1410 MHz
  P(f) = Ps + k * f * V(f)^2                   power
  V(f) = 1 + s * max(0, f - fv) / 1000         voltage relative to its minimum
  E(f) = P(f) * t(f) / B                       energy per token
  f*   = min( sqrt(Ps * b * fmax / (k * a)), fv )   (below the knee, V = 1)

Steps, each printed with its intermediate values:
  1  knee fv, s       non-linear least squares of P(f) to GEMV power
                      (coarse sweep outside 900-1155 MHz + median of the 3 fine passes)
     knee table       two-line fit to the fine-sweep medians (GEMV, read, copy)
  2  time shape       linear least squares of t = A + B'/f to the ncu ALL rows
  3  training fit     scale c (ncu time -> wall time), then Ps, k from measured power
  4  f*               closed form and a 5 MHz grid search of E(f)
  5  test             errors on the clocks not used for fitting; extra energy at f*
Rows at the 300 W limit (P >= --cap W) are left out of the power fits.
"""
import argparse
import csv
import os

import numpy as np
from scipy.optimize import curve_fit

FMAX = 1410.0


def read_csv(path):
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


def V(f, fv, s):
    return 1 + s * np.maximum(0, np.asarray(f, float) - fv) / 1000


def power_model(f, Ps, k, fv, s):
    return Ps + k * f * V(f, fv, s) ** 2


# ---------------------------------------------------------------- step 1: voltage knee
def fine_medians(paths, col):
    """Median over the passes of one column, per row (same lock order in every pass)."""
    runs = [read_csv(p) for p in paths]
    n = min(len(r) for r in runs)
    f = np.array([float(runs[0][i]["lock_mhz"]) for i in range(n)])
    v = np.array([np.median([float(r[i][col]) for r in runs]) for i in range(n)])
    return f, v


def fit_knee(data, cap, verbose=True, fv_fixed=None):
    coarse = {}
    for r in read_csv(os.path.join(data, "micro.csv")):
        f = float(r["gemv_mhz"])
        if f not in coarse:                      # first row at each actual clock
            coarse[f] = float(r["gemv_w"])
    fine = [os.path.join(data, f"micro_fine_r{i}.csv") for i in (1, 2, 3)]
    ff, fp = fine_medians(fine, "gemv_w")
    cx = np.array(sorted(coarse)); cp = np.array([coarse[x] for x in cx])
    out = (cx < 900) | (cx > 1155)               # fine sweep replaces 900-1155 MHz
    x = np.r_[cx[out], ff]; y = np.r_[cp[out], fp]
    o = np.argsort(x); x, y = x[o], y[o]
    keep = y < cap
    if fv_fixed is None:
        p, _ = curve_fit(power_model, x[keep], y[keep], p0=(100, 0.15, 1000, 1),
                         bounds=([0, 0, 600, 0], [300, 1, 1300, 20]), maxfev=50000)
    else:                                        # knee fixed: fit Ps, k, s only
        q, _ = curve_fit(lambda f, Ps, k, s: power_model(f, Ps, k, fv_fixed, s), x[keep], y[keep],
                         p0=(100, 0.15, 1), bounds=([0, 0, 0], [300, 1, 20]), maxfev=50000)
        p = np.array([q[0], q[1], fv_fixed, q[2]])
    res = y[keep] - power_model(x[keep], *p)
    if verbose:
        print("STEP 1  voltage knee: non-linear least squares of P = Ps + k f V(f)^2 to GEMV power")
        print(f"  points used: {keep.sum()} (coarse outside 900-1155 MHz + 3-pass fine medians, P < {cap} W)")
        print(f"  GEMV fit: Ps = {p[0]:.2f} W, k = {p[1]:.5f} W/MHz, fv = {p[2]:.1f} MHz, s = {p[3]:.3f}")
        print(f"  rms residual = {np.sqrt(np.mean(res**2)):.2f} W")
        print(f"  slope jump at fv: k -> k (1 + 2 fv s/1000) = x{1 + 2 * p[2] * p[3] / 1000:.2f}")
    return p[2], p[3]


def knee_table(data):
    fine = [os.path.join(data, f"micro_fine_r{i}.csv") for i in (1, 2, 3)]
    print("\n  two-line fit to the fine-sweep medians (knee = clock with least squared error):")
    print(f"  {'test':6} {'knee MHz':>9} {'below W/MHz':>12} {'above W/MHz':>12} {'ratio':>6}")
    for name in ("gemv", "read", "copy"):
        f, p = fine_medians(fine, f"{name}_w")
        best = None
        for fk in range(960, 1125, 5):
            X = np.column_stack([np.ones_like(f), f, np.maximum(0, f - fk)])
            c, *_ = np.linalg.lstsq(X, p, rcond=None)
            e = ((X @ c - p) ** 2).sum()
            if best is None or e < best[0]:
                best = (e, fk, c)
        _, fk, c = best
        print(f"  {name:6} {fk:9d} {c[1]:12.3f} {c[1] + c[2]:12.3f} {(c[1] + c[2]) / c[1]:6.1f}")


# ---------------------------------------------------------------- step 2: time shape
def time_shape(data, B, verbose=True):
    rows = [r for r in read_csv(os.path.join(data, "clock_compare_groups.csv"))
            if int(r["bs"]) == B and r["group"] == "ALL"]
    f = np.array([float(r["actual_mhz"]) for r in rows])
    t = np.array([float(r["t_ms"]) for r in rows])
    X = np.column_stack([np.ones_like(f), FMAX / f])
    (a, b), *_ = np.linalg.lstsq(X, t, rcond=None)
    if verbose:
        print(f"STEP 2  time shape (B = {B}): least squares of t = a + b * {FMAX:.0f}/f to ncu ALL rows")
        for fi, ti, xi in zip(f, t, X[:, 1]):
            print(f"  f = {fi:6.0f} MHz   x = 1410/f = {xi:.4f}   t = {ti:8.4f} ms   fitted {a + b * xi:8.4f} ms")
        print(f"  a_ncu = {a:.4f} ms, b_ncu = {b:.4f} ms, beta = b/(a+b) = {b / (a + b):.3f}")
    return a, b


# ---------------------------------------------------------------- step 3-5
def sweep_rows(data, B):
    rows = [r for r in read_csv(os.path.join(data, "decode_metrics.csv"))
            if int(r["bs"]) == B and r["mode"] == "clock"]
    rows.sort(key=lambda r: float(r["setting"]))
    lock = np.array([float(r["setting"]) for r in rows])
    f = np.array([float(r["sm_mhz"]) for r in rows])
    t = np.array([float(r["ms_per_tok"]) * B for r in rows])     # step time, ms
    P = np.array([float(r["decode_w"]) for r in rows])
    E = np.array([float(r["j_per_tok"]) for r in rows])
    return lock, f, t, P, E


def fit_level(f, t, P, m, a_n, b_n, fv, s):
    """Scale c and power level Ps, k from the clocks selected by mask m."""
    ts = a_n + b_n * FMAX / f
    c = np.sum(t[m] * ts[m]) / np.sum(ts[m] ** 2)
    x = f * V(f, fv, s) ** 2
    (Ps, k), *_ = np.linalg.lstsq(np.column_stack([np.ones(m.sum()), x[m]]), P[m], rcond=None)
    return c, Ps, k


def predict(f, B, c, a_n, b_n, Ps, k, fv, s):
    t = c * (a_n + b_n * FMAX / f)
    P = Ps + k * f * V(f, fv, s) ** 2
    return t, P, P * t / 1000 / B


def optimum(B, c, a_n, b_n, Ps, k, fv, s, cap_w=300.0):
    grid = np.arange(500, 1400, 5.0)
    t, P, E = predict(grid, B, c, a_n, b_n, Ps, k, fv, s)
    ok = P <= cap_w
    a, b = c * a_n, c * b_n
    closed = min(np.sqrt(Ps * b * FMAX / (k * a)), fv)
    return closed, grid[ok][np.argmin(E[ok])]


def run(data, B, train, fv, s, cap):
    a_n, b_n = time_shape(data, B)
    lock, f, t, P, E = sweep_rows(data, B)
    fbest, Emin = f[np.argmin(E)], E.min()
    print(f"\nSTEP 3  fit to the energy sweep (B = {B}), training clocks: {train}")
    print(f"  {'lock':>5} {'actual f':>9} {'t ms':>9} {'P W':>8} {'E J/tok':>9} {'V^2':>6} {'f V^2':>8}")
    for i in range(len(f)):
        print(f"  {lock[i]:5.0f} {f[i]:9.0f} {t[i]:9.4f} {P[i]:8.2f} {E[i]:9.4f} "
              f"{V(f[i], fv, s)**2:6.3f} {f[i] * V(f[i], fv, s)**2:8.1f}")

    if train == "loo":
        print("\n  leave-one-out: fit on 6 clocks, predict the 7th")
        print(f"  {'held out':>9} {'t err %':>8} {'P err %':>8} {'E err %':>8}")
        for i in range(len(f)):
            m = np.ones(len(f), bool); m[i] = False
            m &= P < cap
            c, Ps, k = fit_level(f, t, P, m, a_n, b_n, fv, s)
            tp, Pp, Ep = predict(f[i:i + 1], B, c, a_n, b_n, Ps, k, fv, s)
            print(f"  {f[i]:9.0f} {100 * (tp[0] / t[i] - 1):8.1f} {100 * (Pp[0] / P[i] - 1):8.1f} "
                  f"{100 * (Ep[0] / E[i] - 1):8.1f}")
        train = "all"                    # also report f* from all clocks

    if train == "all":
        m = np.ones(len(f), bool)
    elif train == "uncapped":
        m = P < cap
    else:
        m = np.isin(lock, [float(x) for x in train.split(",")])
    c, Ps, k = fit_level(f, t, P, m, a_n, b_n, fv, s)
    ts = a_n + b_n * FMAX / f
    print(f"\n  used clocks: {', '.join(f'{x:.0f}' for x in f[m])} MHz")
    print(f"  c = sum(t * t_ncu) / sum(t_ncu^2) = {np.sum(t[m] * ts[m]):.4f} / {np.sum(ts[m]**2):.4f} = {c:.4f}")
    print(f"  wall time: a = c * a_ncu = {c * a_n:.4f} ms, b = c * b_ncu = {c * b_n:.4f} ms")
    print(f"  power: least squares of P = Ps + k * (f V^2): Ps = {Ps:.2f} W, k = {k:.5f} W/MHz")

    closed, fs = optimum(B, c, a_n, b_n, Ps, k, fv, s)
    a, b = c * a_n, c * b_n
    print(f"\nSTEP 4  optimal clock (B = {B})")
    print(f"  closed form: sqrt(Ps b fmax / (k a)) = sqrt({Ps:.2f} * {b:.4f} * {FMAX:.0f} / ({k:.5f} * {a:.4f}))"
          f" = {np.sqrt(Ps * b * FMAX / (k * a)):.1f} MHz; capped at fv: {closed:.1f} MHz")
    print(f"  grid search of E(f), 500-1400 MHz in 5 MHz steps, P <= 300 W: f* = {fs:.0f} MHz")

    tp, Pp, Ep = predict(f, B, c, a_n, b_n, Ps, k, fv, s)
    held = ~m
    print(f"\nSTEP 5  test (B = {B})")
    if held.any():
        print(f"  held-out clocks: {', '.join(f'{x:.0f}' for x in f[held])} MHz")
        print(f"  max |error|: time {100 * np.max(np.abs(tp[held] / t[held] - 1)):.1f}%, "
              f"power {100 * np.max(np.abs(Pp[held] / P[held] - 1)):.1f}%, "
              f"energy {100 * np.max(np.abs(Ep[held] / E[held] - 1)):.1f}%")
    E_at_fs = np.interp(fs, f, E)
    print(f"  measured best clock: {fbest:.0f} MHz ({Emin:.4f} J/tok)")
    print(f"  measured energy at f* (interpolated): {E_at_fs:.4f} J/tok, extra energy = {100 * (E_at_fs / Emin - 1):.1f}%")
    return dict(bs=B, train=train, fv=round(fv, 1), s=round(s, 3), a_ms=round(a, 4), b_ms=round(b, 4),
                beta=round(b_n / (a_n + b_n), 3), c=round(c, 4), Ps_W=round(Ps, 2), k_W_per_MHz=round(k, 5),
                fstar_closed=round(closed, 1), fstar_grid=fs, best_measured=fbest,
                extra_energy_pct=round(100 * (E_at_fs / Emin - 1), 2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=".")
    ap.add_argument("--bs", default="1,64")
    ap.add_argument("--train", default="710,1210", help="'710,1210', 'all', 'uncapped' or 'loo'")
    ap.add_argument("--fv", type=float, default=None, help="fix the knee instead of fitting it")
    ap.add_argument("--s", type=float, default=None, help="fix s instead of fitting it")
    ap.add_argument("--cap", type=float, default=295.0, help="leave out power points at or above this (W)")
    ap.add_argument("--out", default="fitModel_results.csv")
    a = ap.parse_args()

    fv, s = fit_knee(a.data, a.cap)
    knee_table(a.data)
    if a.fv is not None and a.s is None:
        print(f"\n  knee fixed at fv = {a.fv:.0f} MHz: refitting Ps, k, s to GEMV power")
        fv, s = fit_knee(a.data, a.cap, fv_fixed=a.fv)
    elif a.fv is not None:
        fv, s = a.fv, a.s
    print(f"\n  using fv = {fv:.1f} MHz, s = {s:.3f}\n")
    results = []
    for B in [int(x) for x in a.bs.split(",")]:
        print("=" * 78)
        results.append(run(a.data, B, a.train, fv, s, a.cap))
    with open(a.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(results[0]))
        w.writeheader()
        w.writerows(results)
    print(f"\nwrote {a.out}")


if __name__ == "__main__":
    main()
