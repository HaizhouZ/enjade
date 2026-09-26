#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
# Sample the unchanged binary; no SASS patching or cache-rate interpretation.
metrics=gpu__time_duration.sum,sm__cycles_elapsed.avg.per_second,group:smsp__pcsamp_warp_stall_reasons,group:smsp__pcsamp_warp_stall_reasons_not_issued,smsp__pcsamp_sample_count
sudo systemd-run --quiet --wait --collect --pipe \
 --property=MemoryMax=1500M --property=MemorySwapMax=0 --property=RuntimeMaxSec=150s --property=OOMPolicy=kill \
 --working-directory="$PWD" /usr/bin/env PYTHONPATH=src \
 "$PWD/.venv/bin/python" scripts/guard_gpu_check.py --timeout 45 --setup-timeout 100 --min-available-gib 2.5 \
 /opt/nvidia/nsight-compute/2025.3.1/ncu \
 --replay-mode application --app-replay-buffer file --app-replay-mode strict \
 --profile-from-start off --launch-count 16 --metrics "$metrics" \
 --warp-sampling-interval 2 --warp-sampling-max-passes 1 --warp-sampling-buffer-size 8388608 \
 --clock-control none --cache-control none --force-overwrite \
 --export results/contact-cache-native-pc \
 "$PWD/.venv/bin/python" scripts/probe_small_table.py --contact-cache --profile table --profile-pc --profile-tag=-native-pc
