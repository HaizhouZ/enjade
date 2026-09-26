#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
metrics=gpu__time_duration.sum,sm__cycles_elapsed.avg.per_second,smsp__inst_issued.sum,smsp__issue_active.avg.pct_of_peak_sustained_active,smsp__warps_eligible.avg.per_cycle_active,smsp__warps_active.avg.per_cycle_active,smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct,smsp__warp_issue_stalled_barrier_per_warp_active.pct,lts__t_sectors_srcunit_tex_op_read.sum,lts__t_sectors_srcunit_tex_op_read_lookup_hit.sum,dram__bytes_read.sum,dram__bytes_write.sum
replay=app-range
output=results/precompute-neighborhood-counters
extra=()
selection=()
if [[ "${1:-range}" == fp ]]; then
 metrics=smsp__sass_thread_inst_executed_op_fadd_pred_on.sum,smsp__sass_thread_inst_executed_op_fmul_pred_on.sum,smsp__sass_thread_inst_executed_op_ffma_pred_on.sum
 replay=application
 output=results/precompute-neighborhood-fp
 extra=(--profile-pc)
 selection=(--profile-from-start off --launch-count 8)
fi
if [[ "${1:-range}" == pc ]]; then
 metrics=group:smsp__pcsamp_warp_stall_reasons,group:smsp__pcsamp_warp_stall_reasons_not_issued,smsp__pcsamp_sample_count
 replay=application
 output=results/precompute-neighborhood-pc
 extra=(--profile-pc)
 selection=(--profile-from-start off --launch-count 8 --app-replay-buffer file --warp-sampling-interval 2 --warp-sampling-max-passes 1 --warp-sampling-buffer-size 8388608)
fi
sudo systemd-run --quiet --wait --collect --pipe --property=MemoryMax=1G --property=MemorySwapMax=0 --property=RuntimeMaxSec=180s --property=OOMPolicy=kill --working-directory="$PWD" /usr/bin/env PYTHONPATH=src "$PWD/.venv/bin/python" scripts/guard_gpu_check.py --timeout 45 --setup-timeout 120 --min-available-gib 3 /opt/nvidia/nsight-compute/2025.3.1/ncu --replay-mode "$replay" "${selection[@]}" --metrics "$metrics" --clock-control none --cache-control none --force-overwrite --export "$output" "$PWD/.venv/bin/python" scripts/probe_precompute.py --profile compact --neighborhood "${extra[@]}"
