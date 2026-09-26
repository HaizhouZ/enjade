#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
# Native warp sampling only. Per-PC executed counts already exist in the
# focused report; do not combine an instrumented kernel with stall attribution.
metrics=gpu__time_duration.sum,sm__cycles_elapsed.avg.per_second,group:smsp__pcsamp_warp_stall_reasons,group:smsp__pcsamp_warp_stall_reasons_not_issued,smsp__pcsamp_sample_count
variant=${1:-records}
extra=(--direct fp32 --records)
profile=direct-records-fp32
output=results/direct-records-native-pc-256-c0
if [[ $variant == prefetch ]]; then
 extra+=(--prefetch)
 profile=direct-prefetch-fp32
 output=results/direct-prefetch-native-pc-256-c0
 metrics=gpu__time_duration.sum,sm__cycles_elapsed.avg.per_second,group:smsp__pcsamp_warp_stall_reasons_not_issued,smsp__pcsamp_sample_count
elif [[ $variant != records ]]; then
 echo "Expected records or prefetch" >&2
 exit 2
fi
sudo systemd-run --quiet --wait --collect --pipe \
 --property=MemoryMax=2G --property=MemorySwapMax=0 --property=RuntimeMaxSec=180s --property=OOMPolicy=kill \
 --working-directory="$PWD" /usr/bin/env PYTHONPATH=src \
 "$PWD/.venv/bin/python" scripts/guard_gpu_check.py --timeout 20 --setup-timeout 120 --min-available-gib 4 \
 /opt/nvidia/nsight-compute/2025.3.1/ncu \
 --replay-mode application --app-replay-buffer file --app-replay-mode strict \
 --profile-from-start off --launch-count 1 --metrics "$metrics" \
 --warp-sampling-interval 5 --warp-sampling-max-passes 1 --warp-sampling-buffer-size 8388608 \
 --clock-control none --cache-control none --force-overwrite \
 --export "$output" \
 "$PWD/.venv/bin/python" scripts/check_storage_cached.py "${extra[@]}" --profile "$profile"
