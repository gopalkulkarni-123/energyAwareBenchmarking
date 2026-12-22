# Energy-optimal SM clock for LLM decode

This repository measures and explains the SM clock frequency that minimises the
energy per token of LLM decode on an NVIDIA GPU. On an A100 80GB PCIe serving
Qwen3-4B with vLLM and CUDA graphs, a clock lock of 1,010 MHz gives the lowest
energy per token at batch sizes 1 to 64. Two hardware mechanisms set this optimum:
part of the decode step time scales with 1/f although decode is memory-bound, and
power rises steeply above a voltage knee of the GPU. A model with one term for each
mechanism gives a closed form for the optimal clock.

The repository contains the scripts for the three measurements, the model fit, and
the A100 data, so you can reproduce the A100 results or repeat the study on another GPU.

All commands below are run from the repository root.

## Requirements

- An NVIDIA GPU whose SM clock can be locked with `nvidia-smi -lgc` and that reports
  energy through NVML. Tested on an A100 80GB PCIe (300 W limit, SM clock up to 1,410 MHz).
- Python 3.10 with `torch`, `vllm` (tested with 0.31.0), `numpy`, `scipy`, `matplotlib`
  and `nvidia-ml-py` (imported as `pynvml`).
- Nsight Compute (`ncu`) for step 2.
- `sudo` for `nvidia-smi` without a password, to lock clocks and set power limits:
  ```bash
  sudo visudo -f /etc/sudoers.d/nvidia-smi
  # add:  <user> ALL=(root) NOPASSWD: /usr/bin/nvidia-smi   (path from `which nvidia-smi`)
  sudo -n nvidia-smi -L      # check
  ```
- If DCGM runs on the node, stop it before profiling with `ncu` and start it again after:
  ```bash
  sudo systemctl stop dcgm-exporter nvidia-dcgm
  sudo systemctl start nvidia-dcgm dcgm-exporter
  ```
- Reset the clocks after any interrupted run: `sudo nvidia-smi -i 0 -rgc`.

## Quick check: reproduce the A100 results

No GPU is needed. The data in `data/a100Qwen3_4b/` is the data behind the A100 results.

```bash
python3 model/fitModel.py --data data/a100Qwen3_4b --out results/fitModel_results.csv
python3 paper/paperFigs.py --data data/a100Qwen3_4b --out results/paperFigs
python3 paper/rooflineFig.py data/a100Qwen3_4b/roofline_summary.csv
```

`fitModel.py` prints each fitting step. Expected results:

| | B = 1 | B = 64 |
|---|---|---|
| knee fv, slope s | 1,107.8 MHz, 1.114 | same |
| a, b (ms) | 4.855, 2.404 | 9.832, 8.345 |
| beta = b/(a+b) | 0.33 | 0.46 |
| predicted f* | 935 MHz | 1,015 MHz |
| extra energy at f* against the best measured lock | 1.0% | 0.1% |

`rooflineFig.py` writes `fig_roofline.png` in the current folder.

## Run the study on your own GPU

First read the power limits and supported clocks of your GPU:

```bash
python3 step3Energy/dvfs_probe.py probe --gpu 0
```

### Step 1: find the voltage knee (microbenchmark)

A sweep of four kernels (copy, read, GEMV, matrix multiply) over all clock locks.
The GPU's voltage knee shows as a bend in the GEMV power.

```bash
python3 step1Knee/clockSweepMicro.py --gpu 0 --lo 510 --hi 1410 --step 30 \
    --out results/clock_sweep/micro.csv
```

Look at `gemv_w` against `gemv_mhz` and find roughly where the power bends upward.
Then sweep that region finely, three times:

```bash
for r in 1 2 3; do
  python3 step1Knee/clockSweepMicro.py --gpu 0 --lo 900 --hi 1150 --step 15 \
      --out results/clock_sweep/micro_fine_r$r.csv
done
```

On the A100 the bend lies near 1,060 MHz, so the fine sweep ran from 900 to
1,150 MHz. Choose the range around the bend on your GPU.

`step1Knee/measureRoofs.py` measures the bandwidth roof (1 GiB copy) and the compute
roof (8192³ bf16 matrix multiply), each the median of 20 runs. On the A100 these are
1.695 TB/s and 232.8 TFLOP/s.

### Step 2: measure the clock sensitivity (Nsight Compute)

Check first that the `ncu` counters can be trusted on your GPU. Profile the
calibration script and compare the reported FLOPs and bytes with the values in its
comments (137.4 GFLOP for the matrix multiply, 49.8 MB read by the GEMV,
536.9 MB read and written by the copy):

```bash
ncu --profile-from-start off --cache-control none \
    --metrics gpu__time_duration.sum,dram__bytes_read.sum,dram__bytes_write.sum,sm__ops_path_tensor_src_bf16_dst_fp32.sum,sm__sass_thread_inst_executed_op_ffma_pred_on.sum \
    python3 step2Profile/ncu_calib.py
```

Then profile one decode step at three clock locks (on the A100: 510, 810 and
1,410 MHz) for each batch size. The script records 11 counters per kernel: time,
HBM bytes read and written, tensor-core and other FLOPs, and the actual SM clock.

```bash
mkdir -p results/roofline/clocks/{reports,csv,logs}
METRICS=gpu__time_duration.sum,dram__bytes_read.sum,dram__bytes_write.sum,\
sm__ops_path_tensor_src_bf16_dst_fp32.sum,\
sm__sass_thread_inst_executed_op_fadd_pred_on.sum,sm__sass_thread_inst_executed_op_fmul_pred_on.sum,\
sm__sass_thread_inst_executed_op_ffma_pred_on.sum,sm__sass_thread_inst_executed_op_hadd_pred_on.sum,\
sm__sass_thread_inst_executed_op_hmul_pred_on.sum,sm__sass_thread_inst_executed_op_hfma_pred_on.sum,\
gpc__cycles_elapsed.avg.per_second

for B in 1 64; do
  for F in 510 810 1410; do
    sudo nvidia-smi -i 0 -lgc $F,$F
    ncu --profile-from-start off --cache-control none --clock-control none \
        --metrics $METRICS -o results/roofline/clocks/reports/ncu_bs${B}_f${F} \
        python3 workload/bench_vllm.py --model Qwen/Qwen3-4B --bs $B --in-len 1024 \
        --out-len 520 --method decode-window --gpu-mem-util 0.35 \
        --profile-at 512 --profile-steps 1 \
        2>&1 | tee results/roofline/clocks/logs/ncu_bs${B}_f${F}.log
  done
done
sudo nvidia-smi -i 0 -rgc
```

Why these settings:

- `--clock-control none`: by default `ncu` fixes the SM clock itself, which would
  override the clock lock set by `nvidia-smi -lgc`.
- `--profile-at 512`: engine step 0 is the prefill, so step 512 is decode step 512.
  Each request then holds 1,024 prompt tokens and 512 generated tokens, a context of
  about 1,536 tokens. This is where the measurement window of the energy runs (step 3)
  starts, so the profiled step time matches the energy runs. Attention time grows with
  context, so a different step would give a different step time.
- `--out-len 520`: all requests are still running at step 512, and the run stops soon after.
- `--gpu-mem-util 0.35`: a smaller KV pool than in the energy runs (0.90). On the A100
  it still holds about 141,000 tokens, enough for every request at B = 64 without
  preemption, so the profiled step is the same as in the energy runs.

Export each report as a raw CSV in base units:

```bash
for r in results/roofline/clocks/reports/*.ncu-rep; do
  n=$(basename $r .ncu-rep)
  ncu --import $r --csv --page raw --print-units base > results/roofline/clocks/csv/$n.csv
done
```

```bash
python3 step2Profile/clockCompare.py results/roofline/clocks/csv --out results/roofline/clocks
```

This writes `clock_compare_groups.csv`. Its `ALL` rows give the step time at each
clock, which the model uses to find beta. The `b_share` column shows beta per kernel group.

For the roofline, profile one decode step per batch size at the default clock and run:

```bash
python3 step2Profile/rooflineSummary.py ncu_bs1.csv ncu_bs16.csv ...
```

This writes `roofline_summary.csv`. `kernelList.py` and `kernelHist.py` list and plot
the kernels of one step.

### Step 3: measure the energy per token

`dvfs_probe.py` locks each clock or sets each power cap, runs the workload, and
integrates the GPU energy counter over the measurement windows. `workload/bench_vllm.py`
generates 512 and 1,024 tokens per request in two windows. Their difference covers
decode tokens 513 to 1,024 only, so prefill cancels.

```bash
mkdir -p results/dvfs/{csv,logs}
for B in 1 16 32 64; do
  python3 step3Energy/dvfs_probe.py sweep --gpu 0 --reps 5 \
    --caps 150,225,300 --clocks 510,610,710,810,1010,1210,1410 \
    --workload "env CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 \
      HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_USE_FLASHINFER_SAMPLER=0 \
      python3 workload/bench_vllm.py --bs $B --in-len 1024 --out-len 512 \
      --method double-len --warmup 1" \
    --out results/dvfs/csv/dvfs2_bs${B}_seq1024.csv \
    2>&1 | tee results/dvfs/logs/dvfs2_bs${B}.log
done
SRC=results/dvfs/csv python3 step3Energy/extractMetrics.py
```

This is the command used for the A100 data. `bench_vllm.py` loads `Qwen/Qwen3-4B` by
default and uses 90% of GPU memory. `HF_HUB_OFFLINE` and `TRANSFORMERS_OFFLINE` are
for nodes without internet access (the model must already be in the Hugging Face cache).
`VLLM_USE_FLASHINFER_SAMPLER=0` makes vLLM use its own sampler instead of FlashInfer's.

`extractMetrics.py` writes `decode_metrics.csv` in the current folder.
`energyTables.py` turns it into tables of energy per token against the clock.

### Step 4: fit the model

Collect the seven CSVs in one folder and run the fit. Choose two training clocks,
one on each side of the knee.

```bash
mkdir -p data/myGpu
cp decode_metrics.csv results/roofline/clocks/clock_compare_groups.csv \
   results/clock_sweep/micro.csv results/clock_sweep/micro_fine_r*.csv \
   <path>/roofline_summary.csv data/myGpu/
python3 model/fitModel.py --data data/myGpu --train 710,1210
```

`--train loo` fits on all clocks but one and predicts the one left out, for each clock in turn.

## What to change for a new GPU

Several values in the scripts are set for the A100 and Qwen3-4B:

| Value | A100 setting | Where |
|---|---|---|
| maximum SM clock | 1,410 MHz | `model/fitModel.py` (`FMAX`), `paper/paperFigs.py`, `paper/rooflineFig.py` |
| fine-sweep window | 900 to 1,155 MHz | `model/fitModel.py` (step 1), `paper/paperFigs.py` |
| knee search range | 960 to 1,120 MHz | `model/fitModel.py` (`knee_table`), `paper/paperFigs.py` |
| power limit | 300 W (fits skip points at 295 W and above) | `model/fitModel.py` (`--cap`, `optimum`), `paper/paperFigs.py` |
| clock grid for f* | 500 to 1,400 MHz | `model/fitModel.py` (`optimum`), `paper/paperFigs.py` |
| training clocks | 710 and 1,210 MHz | `model/fitModel.py` (`--train`), `paper/paperFigs.py` (`TRAIN`) |
| bandwidth and compute roofs | 1.695 TB/s, 232.8 TFLOP/s | `paper/rooflineFig.py`, `paper/paperFigs.py`, `step2Profile/kernelHist.py` |
| peak bandwidth for comparison | 1.935 TB/s | `step1Knee/measureRoofs.py` |
| clock locks and power caps | see step 3 | `dvfs_probe.py` command |
| GEMV shape | 2560 × 19456 (Qwen3-4B MLP at B = 1) | `step1Knee/clockSweepMicro.py` |

The fine-sweep window and the training clocks depend on where the knee lies, so set
them after step 1.

## Notes

- `workload/bench_vllm_max_concurrency_test.py` has a `--clock-steps` option that
  changes the clock during one run. It needs `clockStepper.py`, which is not part of
  this repository, so the option does not work here. The rest of the script runs normally.
- `paper/paperFigs.py` repeats the model fit to draw the figures. If you change the
  training clocks in `model/fitModel.py`, change `TRAIN` in `paper/paperFigs.py` too.
- `workload/bench_vllm.py` uses 90% of GPU memory by default (`--gpu-mem-util 0.90`),
  which sets the size of the KV cache.
- The `ncu` profiles (step 2) ran without `VLLM_USE_FLASHINFER_SAMPLER=0`, the energy
  runs (step 3) with it. Decoding is greedy, so the token is picked by argmax and
  the FlashInfer sampler is not called: the A100 profiles contain no FlashInfer kernels. The setting does not change the results.
- Results depend on the vLLM version. The A100 data was measured with vLLM 0.31.0 and
  CUDA graphs. Eager mode changes the share of step time that scales with 1/f.