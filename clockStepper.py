"""Change the SM clock lock while vLLM is decoding, and measure each clock.

Used from the decode-window loop of bench_vllm_max_concurrency_test.py:
    from clock_stepper import ClockStepper
    cs = ClockStepper(args.clock_steps, args.bs, args.in_len, ...)   # before the loop
    cs.on_step(n_step, active[-1])                                     # after each eng.step()
    cs.finish()                                                        # after the loop

How it works:
  - waits until all bs requests are running (prefill done)
  - locks clock 1, skips `skip` steps (settling), then measures `per_clock` steps:
    wall time, GPU energy counter, actual SM clock
  - moves to the next clock; with updown=True the list is run up and then down,
    so the growing context affects both directions equally
  - resets the clocks (-rgc) when done, and again in finish()
Writes clock_steps_bs<bs>.csv: one row per clock segment.
"""
import csv
import subprocess
import time

import pynvml


class ClockStepper:
    def __init__(self, clocks, bs, in_len, gpu=0, per_clock=50, skip=10, updown=True,
                 out=None):
        cl = [int(c) for c in str(clocks).split(",")] if isinstance(clocks, str) else list(clocks)
        self.plan = cl + cl[::-1] if updown else cl
        self.bs, self.in_len, self.gpu = bs, in_len, gpu
        self.per_clock, self.skip = per_clock, skip
        self.out = out or f"clock_steps_bs{bs}.csv"
        pynvml.nvmlInit()
        self.h = pynvml.nvmlDeviceGetHandleByIndex(gpu)
        self.seg = -1            # -1: not started; len(plan): finished
        self.first_full = None
        self.rows = []
        need = len(self.plan) * (per_clock + skip)
        print(f"[clock-steps] {len(self.plan)} segments x {per_clock + skip} steps = {need} "
              f"decode steps needed; set --out-len above that", flush=True)

    def _lock(self, f):
        subprocess.run(["sudo", "nvidia-smi", "-i", str(self.gpu), "-lgc", f"{f},{f}"],
                       check=True, stdout=subprocess.DEVNULL)

    def _reset(self):
        subprocess.run(["sudo", "nvidia-smi", "-i", str(self.gpu), "-rgc"],
                       check=False, stdout=subprocess.DEVNULL)

    def _start_segment(self, n_step):
        self.seg_start = n_step
        self.mhz = []
        self.t0 = self.e0 = None
        self._lock(self.plan[self.seg])

    def on_step(self, n_step, active):
        if self.seg >= len(self.plan):
            return
        if self.seg == -1:
            if active == self.bs:                       # all requests running
                self.first_full = n_step
                self.seg = 0
                self._start_segment(n_step)
            return
        k = n_step - self.seg_start                     # steps done in this segment
        if active < self.bs:                            # requests finishing: stop measuring
            print(f"[clock-steps] run ended during segment {self.seg}; stopping", flush=True)
            self.seg = len(self.plan)
            self._reset()
            return
        if k == self.skip:
            self.t0 = time.perf_counter()
            self.e0 = pynvml.nvmlDeviceGetTotalEnergyConsumption(self.h)   # mJ
            self.ctx0 = self.in_len + (n_step - self.first_full)
        elif k > self.skip:
            self.mhz.append(pynvml.nvmlDeviceGetClockInfo(self.h, pynvml.NVML_CLOCK_SM))
        if k == self.skip + self.per_clock:
            dt = time.perf_counter() - self.t0
            J = (pynvml.nvmlDeviceGetTotalEnergyConsumption(self.h) - self.e0) / 1000.0
            ms = 1000 * dt / self.per_clock
            W = J / dt
            row = dict(segment=self.seg, direction="up" if self.seg < len(self.plan) // 2 or
                       len(self.plan) == len(set(self.plan)) else "down",
                       lock_mhz=self.plan[self.seg], sm_mhz=sorted(self.mhz)[len(self.mhz) // 2],
                       ctx_start=self.ctx0, ctx_end=self.ctx0 + self.per_clock,
                       ms_per_step=round(ms, 3), power_w=round(W, 1),
                       j_per_tok=round(W * ms / 1000 / self.bs, 5),
                       tok_per_s=round(1000 * self.bs / ms, 1))
            self.rows.append(row)
            print(f"[clock-steps] {row['direction']:>4} lock {row['lock_mhz']:5d} -> "
                  f"{row['sm_mhz']} MHz  {ms:7.2f} ms/step  {W:6.1f} W  "
                  f"{row['j_per_tok']:.5f} J/tok  ctx {row['ctx_start']}", flush=True)
            self.seg += 1
            if self.seg < len(self.plan):
                self._start_segment(n_step)
            else:
                self._reset()

    def finish(self):
        self._reset()
        if self.rows:
            with open(self.out, "w", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=list(self.rows[0].keys()))
                w.writeheader()
                w.writerows(self.rows)
            print(f"[clock-steps] wrote {self.out} ({len(self.rows)} segments); clocks reset",
                  flush=True)
        try:
            pynvml.nvmlShutdown()
        except Exception:
            pass
