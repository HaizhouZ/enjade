#!/usr/bin/env bash
# One small-batch local launch; never replay the 1024-world timing benchmark.
set -euo pipefail
cd "$(dirname "$0")/.."
kind=${1:-packed}
worlds=${2:-256}
color=${3:-0}
if [[ ! $kind =~ ^(original|packed)$ || ! $worlds =~ ^[0-9]+$ || ! $color =~ ^[0-7]$ ]]; then
    echo "Usage: $0 original|packed [worlds:1..64 or packed256] [color:0..7]" >&2
    exit 2
fi
if (( worlds < 1 || worlds > 64 )) && ! [[ $worlds == 256 && $kind == packed ]]; then
    echo "Counter sampling is limited to 64 worlds; large batches use plain timing." >&2
    exit 2
fi
mkdir -p results
metrics=gpu__time_duration.sum,smsp__inst_executed.sum,smsp__issue_active.avg.pct_of_peak_sustained_active,smsp__warps_eligible.avg.per_cycle_active,sm__warps_active.avg.pct_of_peak_sustained_active,l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum,dram__bytes_read.sum,dram__bytes_write.sum,smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct,smsp__warp_issue_stalled_barrier_per_warp_active.pct,smsp__sass_thread_inst_executed_op_ffma_pred_on.sum,smsp__sass_thread_inst_executed_op_fadd_pred_on.sum,smsp__sass_thread_inst_executed_op_fmul_pred_on.sum
if [[ $worlds == 256 ]]; then
    command=("$PWD/.venv/bin/python" scripts/profile_world_pack_cached.py --profile --color "$color")
    selection=(--profile-from-start off)
else
    command=("$PWD/.venv/bin/python" scripts/bench_world_pack.py --worlds "$worlds" --profile --kind "$kind" --color "$color")
    selection=(--nvtx --nvtx-include 'world_pack_profile/')
fi
# Application replay avoids the device-state backup that exhausted host memory.
# A cgroup limits the profiler AND all descendants; a timeout alone is insufficient.
# No desktop process is paused, so service termination cannot leave it stopped.
sudo systemd-run --quiet --wait --collect --pipe \
    --property=MemoryMax=3G --property=MemorySwapMax=0 \
    --property=RuntimeMaxSec=180s --property=OOMPolicy=kill \
    --working-directory="$PWD" \
    /usr/bin/env PATH=/home/harper/miniconda3/bin:/usr/local/bin:/usr/bin:/bin \
    CUDA_HOME=/home/harper/miniconda3 PYTHONPATH=src \
    TILELANG_CACHE_DIR=/home/harper/.tilelang/cache \
    "$PWD/.venv/bin/python" scripts/guard_gpu_check.py \
    --timeout 20 --setup-timeout 120 --min-available-gib 6 \
    /opt/nvidia/nsight-compute/2025.3.1/ncu \
    --replay-mode application --app-replay-buffer file --app-replay-mode strict \
    "${selection[@]}" --launch-count 1 \
    --metrics "$metrics" --clock-control none --cache-control none \
    --force-overwrite --export "results/world-pack-${kind}-w${worlds}-c${color}" \
    "${command[@]}"
