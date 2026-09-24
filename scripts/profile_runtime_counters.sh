#!/usr/bin/env bash
# Optional administrator counter collection; no driver policy changes.
set -eu
cd /home/harper/Documents/vertex_lab
for stage in ee local apply refit_top; do
  /opt/nvidia/nsight-compute/2025.3.1/ncu \
    --nvtx --nvtx-include 'profile/' --launch-count 1 \
    --section SpeedOfLight --section MemoryWorkloadAnalysis \
    --section WarpStateStats --section Occupancy --section SchedulerStats --section LaunchStats \
    --clock-control none --cache-control none \
    --export "results/ncu-runtime-${stage}-w8" \
    .venv/bin/python scripts/profile_runtime_stage.py --stage "$stage" --worlds 8 \
    --sparse-apply --output results/runtime-stage-code > "/tmp/ncu-runtime-${stage}-admin.log" 2>&1
 done
