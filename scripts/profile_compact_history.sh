#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
variant=${1:?old_contact_cache, compact_direct, compact2, direct_local_only or coop2_local_only}
case "$variant" in old_contact_cache|compact_direct|compact2|direct_local_only|coop2_local_only) ;; *) exit 2;; esac
metrics=gpu__time_duration.sum,sm__cycles_elapsed.avg.per_second,smsp__inst_executed.sum,smsp__thread_inst_executed.sum,lts__t_sectors_srcunit_tex_op_read.sum,l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum,dram__bytes_read.sum,smsp__warp_issue_stalled_barrier_per_warp_active.pct,smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct,smsp__warps_active.avg.per_cycle_active
sudo systemd-run --quiet --wait --collect --pipe --property=MemoryMax=1500M --property=MemorySwapMax=0 --property=RuntimeMaxSec=150s --property=OOMPolicy=kill --working-directory="$PWD" /usr/bin/env PYTHONPATH=src OPENBLAS_NUM_THREADS=1 "$PWD/.venv/bin/python" scripts/guard_gpu_check.py --timeout 45 --setup-timeout 100 --min-available-gib 2.5 /opt/nvidia/nsight-compute/2025.3.1/ncu --replay-mode app-range --metrics "$metrics" --clock-control base --cache-control none --force-overwrite --export "results/history-${variant}" "$PWD/.venv/bin/python" scripts/probe_small_table.py --compact-static uniform-coop --coop-historical --historical-profile "$variant"
