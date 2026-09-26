#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
run_guarded() {
 systemd-run --user --quiet --wait --collect --pipe --property=MemoryMax=1500M --property=MemorySwapMax=0 --property=RuntimeMaxSec=150s --property=OOMPolicy=kill --working-directory="$PWD" /usr/bin/env MALLOC_ARENA_MAX=2 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 CUDA_HOME=/home/harper/miniconda3 PATH=/home/harper/miniconda3/bin:/usr/bin:/bin PYTHONPATH=src "$PWD/.venv/bin/python" scripts/guard_gpu_check.py --setup-timeout 140 --min-available-gib 2.5 "$@"
}
for name in "$@"; do
 run_guarded "$PWD/.venv/bin/python" scripts/lower_compact_static.py "$name"
 run_guarded /home/harper/miniconda3/bin/nvcc -w -O3 -std=c++20 -arch=sm_89 --fmad=true -lineinfo --ptxas-options=-v --ptxas-options=--register-usage-level=10 --cubin -I"$PWD/.venv/lib/python3.11/site-packages/tilelang/src" -I"$PWD/.venv/lib/python3.11/site-packages/tilelang/3rdparty/cutlass/include" "results/compact-static/$name.cu" -o "results/compact-static/$name.cubin"
 sha256sum "results/compact-static/$name.py" "results/compact-static/$name.cu" "results/compact-static/$name.cubin" > "results/compact-static/$name.sha256"
done
