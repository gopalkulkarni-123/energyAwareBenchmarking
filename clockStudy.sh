#!/bin/bash
# clock_study.sh: microbenchmarks, then real decode with clock stepping
set -e
export CUDA_HOME=/usr/local/cuda-13.2
export PATH=$CUDA_HOME/bin:$PATH
mkdir -p results/clock_sweep
trap 'sudo nvidia-smi -i 0 -rgc' EXIT        # always reset the clocks at the end

python3 clockSweepMicro.py 2>&1 | tee results/clock_sweep/micro.log

CL=510,570,630,690,750,810,870,930,990,1050,1110,1170,1230,1290,1350,1410
for bs in 1 16 32 64; do
  python3 bench_vllm_max_concurrency_test.py --bs $bs --in-len 1024 --out-len 2048 \
      --method decode-window --gpu-mem-util 0.90 --clock-steps $CL \
      2>&1 | tee results/clock_sweep/decode_bs$bs.log
  mv clock_steps_bs$bs.csv active_bs$bs.csv results/clock_sweep/
done