#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
variant=${1:?baseline1, baseline4 or resident1}
case "$variant" in baseline1|baseline4|resident1) ;; *) exit 2;; esac
metrics=gpu__time_duration.sum,smsp__warps_active.avg.per_cycle_active,smsp__warps_eligible.avg.per_cycle_active,smsp__issue_active.avg.pct_of_peak_sustained_active,smsp__inst_executed.sum,smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct,smsp__warp_issue_stalled_barrier_per_warp_active.pct
sudo systemd-run --quiet --wait --collect --pipe --property=MemoryMax=1500M --property=MemorySwapMax=0 --property=RuntimeMaxSec=150s --property=OOMPolicy=kill --working-directory="$PWD" /usr/bin/env PYTHONPATH=src OPENBLAS_NUM_THREADS=1 "$PWD/.venv/bin/python" scripts/guard_gpu_check.py --timeout 45 --setup-timeout 100 --min-available-gib 2.5 /opt/nvidia/nsight-compute/2025.3.1/ncu --replay-mode app-range --metrics "$metrics" --clock-control base --cache-control none --force-overwrite --export "results/saturation-${variant}" "$PWD/.venv/bin/python" scripts/probe_small_table.py --compact-static uniform-coop --coop-saturation --coop-components 4 --saturation-profile "$variant"
