#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
metrics=gpu__time_duration.sum,sm__cycles_elapsed.avg.per_second,l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum,l1tex__t_sectors_pipe_lsu_mem_global_op_ld_lookup_hit.sum,l1tex__t_sectors_pipe_lsu_mem_global_op_ld_lookup_miss.sum,lts__t_sectors_srcunit_tex_op_read.sum,lts__t_sectors_srcunit_tex_op_read_lookup_hit.sum,lts__t_sectors_srcunit_tex_op_read_lookup_miss.sum,dram__bytes_read.sum,dram__bytes_write.sum,dram__throughput.avg.pct_of_peak_sustained_elapsed,l1tex__throughput.avg.pct_of_peak_sustained_elapsed,lts__throughput.avg.pct_of_peak_sustained_elapsed,smsp__issue_active.avg.pct_of_peak_sustained_active,smsp__inst_issued.sum,smsp__warps_eligible.avg.per_cycle_active,smsp__warps_active.avg.per_cycle_active,smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct,smsp__sass_thread_inst_executed_op_fadd_pred_on.sum,smsp__sass_thread_inst_executed_op_fmul_pred_on.sum,smsp__sass_thread_inst_executed_op_ffma_pred_on.sum
profile_options=(--profile-from-start off --launch-count 8)
probe_options=(--profile)
report=results/direct8-cache
replay_mode=application
replay_options=(--app-replay-buffer file --app-replay-mode strict)
if [[ "${1:-}" == graph ]]; then
    metrics=${metrics%%,smsp__sass_thread*}
    profile_options=()
    replay_mode=app-range
    replay_options=()
    probe_options+=(--profile-graph)
    report=results/direct8-cache-graph
fi
sudo systemd-run --quiet --wait --collect --pipe \
 --property=MemoryMax=2G --property=MemorySwapMax=0 --property=RuntimeMaxSec=180s --property=OOMPolicy=kill \
 --working-directory="$PWD" /usr/bin/env PYTHONPATH=src \
 "$PWD/.venv/bin/python" scripts/guard_gpu_check.py --timeout 30 --setup-timeout 120 --min-available-gib 4 \
 /opt/nvidia/nsight-compute/2025.3.1/ncu \
 --replay-mode "$replay_mode" "${replay_options[@]}" \
 "${profile_options[@]}" --metrics "$metrics" \
 --clock-control none --cache-control none --force-overwrite \
 --export "$report" \
 "$PWD/.venv/bin/python" scripts/probe_direct8_cached.py "${probe_options[@]}"
