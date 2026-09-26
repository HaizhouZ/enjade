#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
# Per-instruction attribution on the unchanged cached local, no timing claim.
metrics=inst_executed,thread_inst_executed_true,memory_l2_theoretical_sectors_global,memory_l2_theoretical_sectors_global_ideal,memory_access_size_type,memory_access_type,memory_type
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
  --export results/world-pack-source-256-c0 \
  "$PWD/.venv/bin/python" scripts/profile_locality_cache.py previous
