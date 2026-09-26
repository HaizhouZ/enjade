#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
kind=$1
precision=$2
storage_pack=${3:-32}
worlds=${4:-256}
pack_label=
if [[ "$storage_pack" != 32 ]]; then pack_label="pack${storage_pack}-"; fi
prefix="results/storage-${pack_label}${kind}-${precision}"
run_guarded() {
 systemd-run --user --quiet --wait --collect --pipe --property=MemoryMax=2G --property=MemorySwapMax=0 --property=RuntimeMaxSec=120s --property=OOMPolicy=kill --working-directory="$PWD" /usr/bin/env CUDA_HOME=/home/harper/miniconda3 PATH=/home/harper/miniconda3/bin:/usr/bin:/bin PYTHONPATH=src "$PWD/.venv/bin/python" scripts/guard_gpu_check.py --setup-timeout 115 --min-available-gib 4 "$@"
}
run_guarded "$PWD/.venv/bin/python" scripts/lower_storage.py "$kind" "$precision" --storage-pack "$storage_pack" --worlds "$worlds"
run_guarded /home/harper/miniconda3/bin/nvcc -w -O3 -std=c++20 -arch=sm_89 --fmad=true -lineinfo --ptxas-options=-v --ptxas-options=--register-usage-level=10 --cubin -I"$PWD/.venv/lib/python3.11/site-packages/tilelang/src" -I"$PWD/.venv/lib/python3.11/site-packages/tilelang/3rdparty/cutlass/include" "$prefix.cu" -o "$prefix.cubin"
