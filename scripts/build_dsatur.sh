#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
variant=${1:?raw balanced or original}
stage=${2:?cache-local cache-response or metrics}
run_guarded() {
 systemd-run --user --quiet --wait --collect --pipe --property=MemoryMax=1500M --property=MemorySwapMax=0 --property=RuntimeMaxSec=150s --property=OOMPolicy=kill --working-directory="$PWD" /usr/bin/env MALLOC_ARENA_MAX=2 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 CUDA_HOME=/home/harper/miniconda3 PATH=/home/harper/miniconda3/bin:/usr/bin:/bin PYTHONPATH=src "$PWD/.venv/bin/python" scripts/guard_gpu_check.py --setup-timeout 115 --min-available-gib 2.5 "$@"
}
run_guarded "$PWD/.venv/bin/python" scripts/lower_dsatur.py "$stage" --variant "$variant"
run_guarded /home/harper/miniconda3/bin/nvcc -w -O3 -std=c++20 -arch=sm_89 --fmad=true -lineinfo --ptxas-options=-v --ptxas-options=--register-usage-level=10 --cubin -I"$PWD/.venv/lib/python3.11/site-packages/tilelang/src" -I"$PWD/.venv/lib/python3.11/site-packages/tilelang/3rdparty/cutlass/include" "results/dsatur-$variant-$stage.cu" -o "results/dsatur-$variant-$stage.cubin"
sha256sum "results/dsatur-$variant-$stage.cu" "results/dsatur-$variant-$stage.cubin" > "results/dsatur-$variant-$stage.sha256"
