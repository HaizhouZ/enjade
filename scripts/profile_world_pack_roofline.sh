#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
# One cached, unchanged local; application replay cannot back up the device state.
metrics=gpu__time_duration.sum,sm__cycles_elapsed.avg.per_second,dram__cycles_elapsed.avg.per_second,dram__bytes_read.sum,dram__bytes_write.sum,dram__bytes.sum.peak_sustained_elapsed.per_second,dram__throughput.avg.pct_of_peak_sustained_elapsed,smsp__inst_executed.sum,smsp__inst_issued.sum,smsp__inst_issued.avg.peak_sustained,smsp__issue_active.avg.pct_of_peak_sustained_active,smsp__warps_eligible.avg.per_cycle_active,sm__warps_active.avg.pct_of_peak_sustained_active,smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct,smsp__warp_issue_stalled_barrier_per_warp_active.pct,smsp__sass_thread_inst_executed_op_fadd_pred_on.sum,smsp__sass_thread_inst_executed_op_fmul_pred_on.sum,smsp__sass_thread_inst_executed_op_ffma_pred_on.sum,smsp__sass_thread_inst_executed_op_integer_pred_on.sum,smsp__sass_thread_inst_executed_op_memory_pred_on.sum,smsp__sass_thread_inst_executed_op_control_pred_on.sum,smsp__sass_thread_inst_executed_op_bit_pred_on.sum,smsp__sass_thread_inst_executed_op_conversion_pred_on.sum,smsp__sass_thread_inst_executed_op_misc_pred_on.sum,smsp__sass_thread_inst_executed_op_uniform_pred_on.sum
sudo systemd-run --quiet --wait --collect --pipe \
  --property=MemoryMax=2G --property=MemorySwapMax=0 \
  --property=RuntimeMaxSec=180s --property=OOMPolicy=kill \
  --working-directory="$PWD" /usr/bin/env PYTHONPATH=src \
  "$PWD/.venv/bin/python" scripts/guard_gpu_check.py \
  --timeout 20 --setup-timeout 120 --min-available-gib 4 \
  /opt/nvidia/nsight-compute/2025.3.1/ncu \
  --replay-mode application --app-replay-buffer file --app-replay-mode strict \
  --profile-from-start off --launch-count 1 --metrics "$metrics" \
  --clock-control none --cache-control none --force-overwrite \
  --export results/world-pack-roofline-256-c0 \
  "$PWD/.venv/bin/python" scripts/profile_locality_cache.py previous
