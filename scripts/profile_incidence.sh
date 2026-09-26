#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/.."
export PATH=/home/harper/miniconda3/bin:/usr/local/bin:/usr/bin:/bin
export CUDA_HOME=/home/harper/miniconda3
out=${1:-results/incidence-expanded-counters}
mkdir -p "$out"
for pipeline in split incidence_expanded; do
 /opt/nvidia/nsight-compute/2025.3.1/ncu \
  --nvtx --nvtx-include 'local_audit/' --launch-count 1 \
  --section SpeedOfLight --section LaunchStats --section Occupancy \
  --section SchedulerStats --section WarpStateStats --section SourceCounters \
  --section MemoryWorkloadAnalysis_Tables \
  --clock-control none --cache-control none --force-overwrite \
  --export "$out/$pipeline" .venv/bin/python scripts/profile_local_warps.py \
  --pipeline "$pipeline" --worlds 8 --color 0 --output "$out/$pipeline-source" \
  > "$out/$pipeline.log" 2>&1
 /opt/nvidia/nsight-compute/2025.3.1/ncu --import "$out/$pipeline.ncu-rep" \
  --page raw --csv --print-units base > "$out/$pipeline-raw.csv"
done
