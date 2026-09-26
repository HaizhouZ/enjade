#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
variant=${1:?global or table}
[[ "$variant" == global || "$variant" == table ]] || exit 2
granularity=${2:-node}
[[ "$granularity" == node || "$granularity" == graph ]] || exit 2
capture_name=timeline
if [[ "$granularity" == graph ]]; then capture_name=graph-timeline; fi
systemd-run --user --quiet --wait --collect --pipe --property=MemoryMax=1500M --property=MemorySwapMax=0 --property=RuntimeMaxSec=150s --property=OOMPolicy=kill --working-directory="$PWD" /usr/bin/env PYTHONPATH=src "$PWD/.venv/bin/python" scripts/guard_gpu_check.py --timeout 45 --setup-timeout 100 --min-available-gib 2.5 /usr/local/bin/nsys profile --trace=cuda --sample=none --cpuctxsw=none --cuda-graph-trace="$granularity":host-only --capture-range=cudaProfilerApi --capture-range-end=stop --force-overwrite=true --output="results/contact-cache-${variant}-${capture_name}" "$PWD/.venv/bin/python" scripts/probe_small_table.py --contact-cache --profile "$variant" --profile-tag="-${capture_name}"
