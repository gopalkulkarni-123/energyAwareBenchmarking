#!/usr/bin/env python3
"""Bandwidth, compute and power at many SM clock locks (microbenchmarks, no vLLM).

usage: python3 clock_sweep_micro.py [--gpu 0] [--lo 510] [--hi 1410] [--step 30]
                                    [--secs 3] [--out results/clock_sweep/micro.csv]

For each SM clock lock (sudo nvidia-smi -lgc F,F) it runs four tests, each for
--secs seconds, and records the actual SM clock and the average power (from the
GPU's energy counter):
  copy  : y.copy_(x), 1 GiB bf16       -> HBM bandwidth, read + write (TB/s)
  read  : x.sum(), 1 GiB bf16          -> HBM bandwidth, read only (TB/s)
  gemv  : (1 x 2560) @ (2560 x 19456)  -> a decode-like matmul at batch 1 (TB/s)
  mm    : 8192^3 bf16 matmul           -> compute (TFLOP/s)
Plus idle power at each clock. The clocks are reset (-rgc) at the end, also on Ctrl-C.
Needs: torch, pynvml (nvidia-ml-py), and sudo for nvidia-smi without a password.
"""
import argparse
import csv
import os
import subprocess
import time

import pynvml
import torch


def lock(gpu, f):
    subprocess.run(["sudo", "nvidia-smi", "-i", str(gpu), "-lgc", f"{f},{f}"],
                   check=True, stdout=subprocess.DEVNULL)


def reset(gpu):
    subprocess.run(["sudo", "nvidia-smi", "-i", str(gpu), "-rgc"],
                   check=False, stdout=subprocess.DEVNULL)


def run_for(fn, secs, h):
    """Repeat fn for about secs seconds. Returns (calls, seconds, average W, SM MHz)."""
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    clocks = []
    e0 = pynvml.nvmlDeviceGetTotalEnergyConsumption(h)        # mJ
    t0 = time.perf_counter()
    n = 0
    while time.perf_counter() - t0 < secs:
        for _ in range(10):
            fn()
        n += 10
        torch.cuda.synchronize()
        clocks.append(pynvml.nvmlDeviceGetClockInfo(h, pynvml.NVML_CLOCK_SM))
    dt = time.perf_counter() - t0
    e1 = pynvml.nvmlDeviceGetTotalEnergyConsumption(h)
    return n, dt, (e1 - e0) / 1000.0 / dt, sorted(clocks)[len(clocks) // 2]


def idle_power(secs, h):
    torch.cuda.synchronize()
    e0 = pynvml.nvmlDeviceGetTotalEnergyConsumption(h)
    t0 = time.perf_counter()
    time.sleep(secs)
    dt = time.perf_counter() - t0
    return (pynvml.nvmlDeviceGetTotalEnergyConsumption(h) - e0) / 1000.0 / dt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--lo", type=int, default=510)
    ap.add_argument("--hi", type=int, default=1410)
    ap.add_argument("--step", type=int, default=30)
    ap.add_argument("--secs", type=float, default=3.0)
    ap.add_argument("--out", default="results/clock_sweep/micro.csv")
    a = ap.parse_args()
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)

    pynvml.nvmlInit()
    h = pynvml.nvmlDeviceGetHandleByIndex(a.gpu)
    torch.cuda.set_device(0)          # with CUDA_VISIBLE_DEVICES unset this is GPU 0
    dev = "cuda"
    n_copy = 2 ** 29                  # 1 GiB in bf16
    x = torch.randn(n_copy, device=dev, dtype=torch.bfloat16)
    y = torch.empty_like(x)
    v = torch.randn(1, 2560, device=dev, dtype=torch.bfloat16)
    W = torch.randn(2560, 19456, device=dev, dtype=torch.bfloat16)
    A = torch.randn(8192, 8192, device=dev, dtype=torch.bfloat16)
    B = torch.randn(8192, 8192, device=dev, dtype=torch.bfloat16)
    C = torch.empty_like(A)
    bytes_copy, bytes_read = 2 * x.numel() * 2, x.numel() * 2
    bytes_gemv = W.numel() * 2
    flops_mm = 2 * 8192 ** 3

    tests = {
        "copy": (lambda: y.copy_(x), bytes_copy, "bw"),
        "read": (lambda: x.sum(), bytes_read, "bw"),
        "gemv": (lambda: torch.matmul(v, W), bytes_gemv, "bw"),
        "mm": (lambda: torch.matmul(A, B, out=C), flops_mm, "flops"),
    }
    clocks = list(range(a.lo, a.hi + 1, a.step))
    if clocks[-1] != a.hi:
        clocks.append(a.hi)
    cols = ["lock_mhz", "idle_w"] + [f"{t}_{k}" for t in tests for k in ("mhz", "w", "val")]
    rows = []
    print(f"{len(clocks)} clocks x {len(tests)} tests x {a.secs:.0f} s, about "
          f"{len(clocks) * (len(tests) * (a.secs + 1) + 2) / 60:.0f} min")
    try:
        for f in clocks:
            lock(a.gpu, f)
            time.sleep(0.5)
            r = {"lock_mhz": f, "idle_w": round(idle_power(1.0, h), 1)}
            msg = [f"lock {f:5d}"]
            for name, (fn, work, kind) in tests.items():
                n, dt, w, mhz = run_for(fn, a.secs, h)
                val = n * work / dt / 1e12          # TB/s or TFLOP/s
                r.update({f"{name}_mhz": mhz, f"{name}_w": round(w, 1), f"{name}_val": round(val, 4)})
                unit = "TB/s" if kind == "bw" else "TFLOP/s"
                msg.append(f"{name} {val:7.3f} {unit} {w:5.0f} W @ {mhz} MHz")
            rows.append(r)
            print(" | ".join(msg), flush=True)
    finally:
        reset(a.gpu)
        pynvml.nvmlShutdown()
        if rows:
            with open(a.out, "w", newline="") as fh:
                wr = csv.DictWriter(fh, fieldnames=cols)
                wr.writeheader()
                wr.writerows(rows)
            print(f"wrote {a.out} ({len(rows)} clocks); clocks reset with -rgc")


if __name__ == "__main__":
    main()
