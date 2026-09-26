#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
variant=$1
case "$variant" in original|fp32|fp16) ;; *) exit 2;; esac
metrics=gpu__time_duration.sum,dram__bytes_read.sum,dram__bytes_write.sum,smsp__inst_executed.sum,sm__warps_active.avg.pct_of_peak_sustained_active,smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct,l1tex__t_sector_hit_rate.pct,lts__t_sector_hit_rate.pct,l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum,lts__t_sectors_op_read.sum
sudo systemd-run --quiet --wait --collect --pipe \
 --property=MemoryMax=2G --property=MemorySwapMax=0 --property=RuntimeMaxSec=180s --property=OOMPolicy=kill \
 --working-directory="$PWD" /usr/bin/env PYTHONPATH=src \
 "$PWD/.venv/bin/python" scripts/guard_gpu_check.py --timeout 20 --setup-timeout 120 --min-available-gib 4 \
 /opt/nvidia/nsight-compute/2025.3.1/ncu --replay-mode application --app-replay-buffer file --app-replay-mode strict \
 --profile-from-start off --launch-count 1 --metrics "$metrics" --clock-control none --cache-control none \
 --force-overwrite --export "results/storage-${variant}-256-c0" \
 "$PWD/.venv/bin/python" scripts/check_storage_cached.py --profile "$variant"
