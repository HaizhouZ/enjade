#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
variant=${1:-fp16}
extra=()
case "$variant" in
 fp16) output=results/storage-pipeline-256-c0 ;;
 stream-fp16) output=results/streamline-pipeline-256-c0; extra=(--streamline) ;;
 direct-prefetch-fp32) output=results/direct-prefetch-fp32-pipeline-256-c0; extra=(--direct fp32 --records --prefetch) ;;
 direct-records-fp32) output=results/direct-records-fp32-pipeline-256-c0; extra=(--direct fp32 --records) ;;
 direct-address-fp32) output=results/direct-address-fp32-pipeline-256-c0; extra=(--direct fp32 --address) ;;
 direct-address-control) output=results/direct-address-control-pipeline-256-c0; variant=direct-fp32; extra=(--direct fp32 --address) ;;
 direct-fp32) output=results/direct-fp32-pipeline-256-c0; extra=(--direct fp32) ;;
 direct-t64-fp32|direct-t256-fp32) output=results/${variant}-pipeline-${3:-256}-c0; extra=(--direct fp32 --thread-tiles --active-worlds "${3:-256}") ;;
 direct-t128-fp32) output=results/${variant}-pipeline-${3:-256}-c0; variant=direct-fp32; extra=(--direct fp32 --thread-tiles --active-worlds "${3:-256}") ;;
 direct-w32-fp32) output=results/${variant}-pipeline-256-c0; variant=direct-fp32; extra=(--direct fp32 --world-tiles) ;;
 direct-w16-fp32|direct-w8-fp32) output=results/${variant}-pipeline-256-c0; extra=(--direct fp32 --world-tiles) ;;
 direct-fp16) output=results/direct-fp16-pipeline-256-c0; extra=(--direct fp16) ;;
 *) echo "Expected fp16, stream-fp16 or direct-fp32/fp16" >&2; exit 2 ;;
esac
metrics=gpu__time_duration.sum,sm__cycles_elapsed.avg.per_second,dram__bytes_read.sum,dram__bytes_write.sum,dram__bytes.sum.peak_sustained_elapsed.per_second,dram__throughput.avg.pct_of_peak_sustained_elapsed,smsp__inst_issued.sum,smsp__inst_executed.sum,smsp__issue_active.avg.pct_of_peak_sustained_active,smsp__warps_eligible.avg.per_cycle_active,smsp__warps_active.avg.per_cycle_active,sm__warps_active.avg.pct_of_peak_sustained_active,smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct,smsp__warp_issue_stalled_short_scoreboard_per_warp_active.pct,smsp__warp_issue_stalled_wait_per_warp_active.pct,smsp__warp_issue_stalled_barrier_per_warp_active.pct,smsp__warp_issue_stalled_math_pipe_throttle_per_warp_active.pct,smsp__warp_issue_stalled_mio_throttle_per_warp_active.pct,smsp__warp_issue_stalled_lg_throttle_per_warp_active.pct,smsp__warp_issue_stalled_not_selected_per_warp_active.pct,smsp__sass_thread_inst_executed_op_fadd_pred_on.sum,smsp__sass_thread_inst_executed_op_fmul_pred_on.sum,smsp__sass_thread_inst_executed_op_ffma_pred_on.sum,smsp__sass_thread_inst_executed_op_integer_pred_on.sum,smsp__sass_thread_inst_executed_op_memory_pred_on.sum,smsp__sass_thread_inst_executed_op_control_pred_on.sum,smsp__sass_thread_inst_executed_op_bit_pred_on.sum,smsp__sass_thread_inst_executed_op_conversion_pred_on.sum,smsp__sass_thread_inst_executed_op_misc_pred_on.sum,smsp__sass_thread_inst_executed_op_uniform_pred_on.sum
if [[ ${2:-full} == focused ]]; then
 metrics=gpu__time_duration.sum,sm__cycles_elapsed.avg.per_second,dram__bytes_read.sum,dram__bytes_write.sum,smsp__inst_issued.sum,smsp__warps_eligible.avg.per_cycle_active,smsp__warps_active.avg.per_cycle_active,smsp__issue_active.avg.pct_of_peak_sustained_active,smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct,smsp__warp_issue_stalled_barrier_per_warp_active.pct,smsp__sass_thread_inst_executed_op_fadd_pred_on.sum,smsp__sass_thread_inst_executed_op_fmul_pred_on.sum,smsp__sass_thread_inst_executed_op_ffma_pred_on.sum
 output=${output}-focused
fi
sudo systemd-run --quiet --wait --collect --pipe \
 --property=MemoryMax=2G --property=MemorySwapMax=0 --property=RuntimeMaxSec=180s --property=OOMPolicy=kill \
 --working-directory="$PWD" /usr/bin/env PYTHONPATH=src \
 "$PWD/.venv/bin/python" scripts/guard_gpu_check.py --timeout 20 --setup-timeout 120 --min-available-gib 4 \
 /opt/nvidia/nsight-compute/2025.3.1/ncu --replay-mode application --app-replay-buffer file --app-replay-mode strict \
 --profile-from-start off --launch-count 1 --metrics "$metrics" --clock-control none --cache-control none \
 --force-overwrite --export "$output" \
 "$PWD/.venv/bin/python" scripts/check_storage_cached.py --profile "$variant" "${extra[@]}"
