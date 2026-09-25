#!/usr/bin/env bash
# Serial, read-only profiling with existing authorization; no driver/clock changes.
set -eu
cd "$(dirname "$0")/.."
export PATH=/home/harper/miniconda3/bin:/usr/local/bin:/usr/bin:/bin
export CUDA_HOME=/home/harper/miniconda3
if (( $# == 0 )); then set -- contracted indexed soa positions; fi
for variant in "$@"; do
  /opt/nvidia/nsight-compute/2025.3.1/ncu \
    --nvtx --nvtx-include 'profile/' --launch-count 1 \
    --section SpeedOfLight --section MemoryWorkloadAnalysis \
    --section MemoryWorkloadAnalysis_Tables --section SourceCounters \
    --section WarpStateStats --section Occupancy --section SchedulerStats \
    --section LaunchStats --clock-control none --cache-control none \
    --import-source yes --force-overwrite --export "results/ncu-access-${variant}" \
    .venv/bin/python scripts/profile_runtime_stage.py --stage local \
    --worlds 8 --local-schedule "$variant" --output "results/access-stage-${variant}" \
    > "results/ncu-access-${variant}.log" 2>&1
done
