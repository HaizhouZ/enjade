#!/usr/bin/env bash
# All elapsed times come from Nsight; no production timing instrumentation.
set -euo pipefail
cd "$(dirname "$0")/.."
output=${1:-results/runtime-nsight}
if (( $# )); then shift; fi
mkdir -p "$(dirname "$output")"
cuda_root=${CUDA_HOME:-/home/harper/miniconda3}
nsys=${NSYS_BIN:-/usr/local/bin/nsys}
systemd-run --user --quiet --wait --collect --pipe \
  --property=MemoryMax=1800M --property=MemorySwapMax=0 \
  --property=RuntimeMaxSec=180s --property=OOMPolicy=kill \
  --working-directory="$PWD" \
  /usr/bin/env CUDA_HOME="$cuda_root" PATH="$cuda_root/bin:/usr/bin:/bin" \
  MALLOC_ARENA_MAX=2 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  PYTHONPATH=src VERTEX_NSIGHT_PROFILE=1 \
  .venv/bin/python scripts/guard_gpu_check.py \
  --timeout 60 --setup-timeout 150 --min-available-gib 2.5 \
  "$nsys" profile --trace=cuda,nvtx --sample=none --cpuctxsw=none \
  --cuda-graph-trace=node --capture-range=cudaProfilerApi \
  --capture-range-end=repeat --force-overwrite=true --output="$output" \
  .venv/bin/python scripts/profile_runtime_worlds.py "$@" --output="${output}-config.json"
# Nsight repeat ranges may produce suffixed reports for multiple world counts.
for report in "${output}"*.nsys-rep; do
  "$nsys" export --type=sqlite --force-overwrite=true \
    --output="${report%.nsys-rep}.sqlite" "$report"
  .venv/bin/python scripts/summarize_runtime_nsight.py \
    "${report%.nsys-rep}.sqlite" --output="${report%.nsys-rep}-timing.json"
done
