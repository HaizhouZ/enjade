#!/usr/bin/env bash
# Invoke with temporary administrator privileges only if GPU counters require it.
# No driver settings are changed. PATH must include the tested CUDA compiler.
set -eu
cd /home/harper/Documents/vertex_lab
for entry in base:fused striped320:fused striped320:owned; do
  config=${entry%:*}
  method=${entry#*:}
  /opt/nvidia/nsight-compute/2025.3.1/ncu \
    --target-processes all --kernel-name regex:main_kernel --launch-skip 10 --launch-count 1 \
    --section SpeedOfLight --section MemoryWorkloadAnalysis \
    --section WarpStateStats --section Occupancy --section SchedulerStats --section LaunchStats \
    --clock-control none --cache-control none \
    --export "results/ncu-final-${config}-${method}" \
    /home/harper/Documents/vertex_lab/.venv/bin/python scripts/throughput.py \
    data/native-probes/probe_56/sweep.npz \
    --output "results/profile-final-${config}-${method}" --configs "$config" --profile "$method" \
    > "data/ncu-final-${config}-${method}.log" 2>&1
done
