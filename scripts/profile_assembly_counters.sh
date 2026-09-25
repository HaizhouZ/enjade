#!/usr/bin/env bash
# Serial, authorized counter diagnostics; timings are measured separately.
set -eu
cd "$(dirname "$0")/.."
export PATH=/home/harper/miniconda3/bin:/usr/local/bin:/usr/bin:/bin
export CUDA_HOME=/home/harper/miniconda3
if [ "$#" -eq 0 ]; then set -- offsets assembly symmetric contact_serial serial; fi
for pipeline in "$@"; do
  /opt/nvidia/nsight-compute/2025.3.1/ncu \
    --nvtx --nvtx-include 'profile/' --launch-count 8 \
    --section SourceCounters --section Occupancy --section SchedulerStats \
    --clock-control none --cache-control none --force-overwrite \
    --export "results/ncu-assembly-final-${pipeline}" \
    .venv/bin/python scripts/profile_runtime_stage.py --stage local --worlds 8 \
    --local-schedule contiguous --pipeline "$pipeline" --sweep \
    --output "results/assembly-final-source-${pipeline}" \
    > "results/ncu-assembly-final-${pipeline}.log" 2>&1
  /opt/nvidia/nsight-compute/2025.3.1/ncu --import "results/ncu-assembly-final-${pipeline}.ncu-rep" \
    --page raw --csv > "results/ncu-assembly-final-${pipeline}-raw.csv"
done
