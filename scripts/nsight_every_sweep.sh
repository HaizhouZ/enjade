#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/.."
export PATH=/home/harper/miniconda3/bin:/usr/local/bin:/usr/bin:/bin
export CUDA_HOME=/home/harper/miniconda3
mkdir -p results/nsight-every-sweep
for worlds in 8 1; do
 /opt/nvidia/nsight-compute/2025.3.1/ncu \
  --nvtx --nvtx-include 'measure/' --metrics gpu__time_duration.sum \
  --clock-control none --cache-control none --force-overwrite \
  --export "results/nsight-every-sweep/w${worlds}" \
  .venv/bin/python scripts/nsight_every_sweep.py --worlds "$worlds" \
  > "results/nsight-every-sweep/w${worlds}.log" 2>&1
 /opt/nvidia/nsight-compute/2025.3.1/ncu \
  --import "results/nsight-every-sweep/w${worlds}.ncu-rep" \
  --page raw --csv --print-nvtx-rename kernel --print-units base \
  > "results/nsight-every-sweep/w${worlds}-raw.csv"
done
