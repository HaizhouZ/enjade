#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mode=${1:-lookahead}
case "$mode" in lookahead|serial|boundary|contact|full|response|payload|payload-early) ;; *) exit 2;; esac
run_guarded() {
 systemd-run --user --quiet --wait --collect --pipe --property=MemoryMax=1500M --property=MemorySwapMax=0 --property=RuntimeMaxSec=150s --property=OOMPolicy=kill --working-directory="$PWD" /usr/bin/env MALLOC_ARENA_MAX=2 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 CUDA_HOME=/home/harper/miniconda3 PATH=/home/harper/miniconda3/bin:/usr/bin:/bin PYTHONPATH=src "$PWD/.venv/bin/python" scripts/guard_gpu_check.py --setup-timeout 115 --min-available-gib 2.5 "$@"
}
opts=()
if [[ "$mode" == serial ]]; then opts+=(--serial); fi
stage=cache-local
if [[ "$mode" != serial && "$mode" != lookahead ]]; then opts+=(--extension "$mode"); fi
if [[ "$mode" == response ]]; then stage=cache-response; fi
run_guarded "$PWD/.venv/bin/python" scripts/lower_index_pipeline.py "$stage" "${opts[@]}"
run_guarded /home/harper/miniconda3/bin/nvcc -w -O3 -std=c++20 -arch=sm_89 --fmad=true -lineinfo --ptxas-options=-v --ptxas-options=--register-usage-level=10 --cubin -I"$PWD/.venv/lib/python3.11/site-packages/tilelang/src" -I"$PWD/.venv/lib/python3.11/site-packages/tilelang/3rdparty/cutlass/include" "results/index-pipeline-$mode.cu" -o "results/index-pipeline-$mode.cubin"
# A successful build binds source and binary; a failed build cannot validate stale cubins.
sha256sum "results/index-pipeline-$mode.cu" "results/index-pipeline-$mode.cubin" > "results/index-pipeline-$mode.sha256"
