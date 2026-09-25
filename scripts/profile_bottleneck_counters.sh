#!/usr/bin/env bash
# Read-only counter probes. Invoke with existing profiling permission if needed.
# No clock/driver policy changes. Never run concurrently with GPU timing jobs.
set -eu
cd "$(dirname "$0")/.."
export PATH=/home/harper/miniconda3/bin:/usr/local/bin:/usr/bin:/bin
export CUDA_HOME=/home/harper/miniconda3
for worlds in 1 8; do
  /opt/nvidia/nsight-compute/2025.3.1/ncu \
    --nvtx --nvtx-include 'profile/' --launch-count 1 \
    --section SpeedOfLight --section MemoryWorkloadAnalysis \
    --section MemoryWorkloadAnalysis_Tables --section SourceCounters \
    --section WarpStateStats --section Occupancy --section SchedulerStats \
    --section LaunchStats --clock-control none --cache-control none \
    --force-overwrite --export "results/ncu-bottleneck-w${worlds}" \
    .venv/bin/python scripts/profile_runtime_stage.py --stage local \
    --worlds "$worlds" --local-schedule contracted \
    > "results/ncu-bottleneck-w${worlds}.log" 2>&1
done
