#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
.venv/bin/python - <<'PY'
from pathlib import Path
r=Path('results/compact-static')
for base in ('uniform','local-generic'):
 s=(r/f'coop2-{base}.cu').read_text()
 assert s.count('__launch_bounds__(128, 1)') == 1
 (r/f'resident6-{base}.cu').write_text(s.replace('__launch_bounds__(128, 1)', '__launch_bounds__(128, 6)'))
PY
for base in uniform local-generic; do
 systemd-run --user --quiet --wait --collect --pipe --property=MemoryMax=1500M --property=MemorySwapMax=0 --property=RuntimeMaxSec=150s --property=OOMPolicy=kill --working-directory="$PWD" /usr/bin/env MALLOC_ARENA_MAX=2 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 "$PWD/.venv/bin/python" scripts/guard_gpu_check.py --setup-timeout 140 --min-available-gib 2.5 /home/harper/miniconda3/bin/nvcc -w -O3 -std=c++20 -arch=sm_89 --fmad=true -lineinfo --ptxas-options=-v --ptxas-options=--register-usage-level=10 --cubin -I"$PWD/.venv/lib/python3.11/site-packages/tilelang/src" -I"$PWD/.venv/lib/python3.11/site-packages/tilelang/3rdparty/cutlass/include" "results/compact-static/resident6-$base.cu" -o "results/compact-static/resident6-$base.cubin"
 sha256sum "results/compact-static/resident6-$base.cu" "results/compact-static/resident6-$base.cubin" > "results/compact-static/resident6-$base.sha256"
done
