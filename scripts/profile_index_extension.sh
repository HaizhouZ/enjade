#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
variant=${1:?global or table}
[[ "$variant" == global || "$variant" == table ]] || exit 2
extension=${2:-complete}
case "$extension" in complete|payload|payload-early) ;; *) exit 2;; esac
metrics=gpu__time_duration.sum,sm__cycles_elapsed.avg.per_second,smsp__inst_issued.sum,smsp__cycles_elapsed.sum,smsp__cycles_active.sum,smsp__issue_active.sum,smsp__warps_eligible.avg.per_cycle_active,smsp__warps_active.avg.per_cycle_active,smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct,smsp__warp_issue_stalled_short_scoreboard_per_warp_active.pct,smsp__warp_issue_stalled_barrier_per_warp_active.pct,l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum,lts__t_sectors_srcunit_tex_op_read.sum,dram__bytes_read.sum
sudo systemd-run --quiet --wait --collect --pipe --property=MemoryMax=1500M --property=MemorySwapMax=0 --property=RuntimeMaxSec=150s --property=OOMPolicy=kill --working-directory="$PWD" /usr/bin/env PYTHONPATH=src "$PWD/.venv/bin/python" scripts/guard_gpu_check.py --timeout 45 --setup-timeout 100 --min-available-gib 2.5 /opt/nvidia/nsight-compute/2025.3.1/ncu --replay-mode app-range --metrics "$metrics" --clock-control base --cache-control none --force-overwrite --export "results/index-pipeline-extension-${extension}-${variant}-current-audit" "$PWD/.venv/bin/python" scripts/probe_small_table.py --index-pipeline --index-extension "$extension" --index-profile-evolving --profile "$variant" --profile-tag=-current-audit
