#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
variant=${1:?Specify previous or locality}
[[ $variant == previous || $variant == locality ]] || exit 2
metrics=gpu__time_duration.sum,l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum,l1tex__t_sectors_pipe_lsu_mem_global_op_ld_lookup_hit.sum,l1tex__t_sectors_pipe_lsu_mem_global_op_ld_lookup_miss.sum,lts__t_sectors_srcunit_tex_op_read.sum,lts__t_sectors_srcunit_tex_op_read_lookup_hit.sum,lts__t_sectors_srcunit_tex_op_read_lookup_miss.sum,dram__bytes_read.sum,dram__bytes_write.sum,smsp__inst_executed.sum,smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct,smsp__warp_issue_stalled_barrier_per_warp_active.pct,smsp__warps_eligible.avg.per_cycle_active,sm__warps_active.avg.pct_of_peak_sustained_active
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
  --export "results/world-pack-cache-$variant" \
  "$PWD/.venv/bin/python" scripts/profile_locality_cache.py "$variant"
