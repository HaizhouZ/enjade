#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
kind=$1
mode=${2:-window}
extra=()
prefix="results/precompute-${kind}"
if [[ "$mode" == neighborhood ]]; then extra=(--neighborhood); prefix="results/precompute-neighborhood-${kind}"; fi
run_guarded() {
 systemd-run --user --quiet --wait --collect --pipe --property=MemoryMax=2G --property=MemorySwapMax=0 --property=RuntimeMaxSec=120s --property=OOMPolicy=kill --working-directory="$PWD" /usr/bin/env MALLOC_ARENA_MAX=2 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_HOME=/home/harper/miniconda3 PATH=/home/harper/miniconda3/bin:/usr/bin:/bin PYTHONPATH=src "$PWD/.venv/bin/python" scripts/guard_gpu_check.py --setup-timeout 115 --min-available-gib 4 "$@"
}
run_guarded "$PWD/.venv/bin/python" scripts/lower_precompute.py "$kind" "${extra[@]}"
run_guarded /home/harper/miniconda3/bin/nvcc -w -O3 -std=c++20 -arch=sm_89 --fmad=true -lineinfo --ptxas-options=-v --ptxas-options=--register-usage-level=10 --cubin -I"$PWD/.venv/lib/python3.11/site-packages/tilelang/src" -I"$PWD/.venv/lib/python3.11/site-packages/tilelang/3rdparty/cutlass/include" "${prefix}.cu" -o "${prefix}.cubin"
