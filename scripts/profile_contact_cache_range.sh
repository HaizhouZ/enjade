#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
variant=${1:?global or table}
clock_control=${2:-none}
[[ "$clock_control" == none || "$clock_control" == base ]] || exit 2
tag=audit
if [[ "$clock_control" == base ]]; then tag=locked-audit; fi
[[ "$variant" == global || "$variant" == table ]] || exit 2
metrics=smsp__cycles_active.sum,smsp__cycles_elapsed.sum,smsp__issue_active.sum,sm__cycles_active.sum,sm__cycles_elapsed.sum,gpu__time_duration.sum,sm__cycles_elapsed.avg.per_second,smsp__inst_issued.sum,smsp__issue_active.avg.pct_of_peak_sustained_active,smsp__warps_eligible.avg.per_cycle_active,smsp__warps_active.avg.per_cycle_active,smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct,smsp__warp_issue_stalled_short_scoreboard_per_warp_active.pct,smsp__warp_issue_stalled_barrier_per_warp_active.pct,l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum,l1tex__t_sectors_pipe_lsu_mem_global_op_ld_lookup_hit.sum,lts__t_sectors_srcunit_tex_op_read.sum,lts__t_sectors_srcunit_tex_op_read_lookup_hit.sum,l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum,dram__bytes_read.sum,dram__bytes_write.sum
sudo systemd-run --quiet --wait --collect --pipe --property=MemoryMax=1500M --property=MemorySwapMax=0 --property=RuntimeMaxSec=150s --property=OOMPolicy=kill --working-directory="$PWD" /usr/bin/env PYTHONPATH=src "$PWD/.venv/bin/python" scripts/guard_gpu_check.py --timeout 45 --setup-timeout 100 --min-available-gib 2.5 /opt/nvidia/nsight-compute/2025.3.1/ncu --replay-mode app-range --metrics "$metrics" --clock-control "$clock_control" --cache-control none --force-overwrite --export "results/contact-cache-${variant}-${tag}" "$PWD/.venv/bin/python" scripts/probe_small_table.py --contact-cache --profile "$variant" --profile-tag="-${tag}"
