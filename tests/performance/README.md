# Production regressions and timing

Run from the repository root. Triangle and analytic primitive contact use the
shared production pipeline. VBD remains available; installing dual-state PCG
selects BSR＋burst with RF (20×5 for the Franka benchmark).
Native PCG/resident executors are removed. Tetrahedra and condensed MPM are not
supported by BSR and fail explicitly.

The local precompiled library is installed in `src/vertex_lab/aot/artifacts`.
Import, scene preparation and simulation use it by default. `VERTEX_KERNEL_LIBRARY`
can explicitly select another compatible build; missing artifacts fail rather
than silently compiling. The local artifacts target sm_89 and are Git-ignored.
To reproduce the complete retained operation inventory offline:

```sh
PYTHONPATH=src .venv/bin/python -m vertex_lab.aot.build \
  --output src/vertex_lab/aot/artifacts --architecture sm_89 \
  --selection configs/aot/production.json
PYTHONPATH=src .venv/bin/python -m vertex_lab.burst.build --arch sm_89
```

The selection contains operation/ABI choices, not scene or world counts. TileLang
and nvcc are build dependencies only. Incremental build supports `--only NAME`.

## Core checks

```sh
PYTHONPATH=src .venv/bin/python tests/performance/check_bsr_only.py --output results/bsr-only/contract.json
PYTHONPATH=src .venv/bin/python tests/performance/check_contact_sources.py
PYTHONPATH=src .venv/bin/python tests/performance/check_row_capacity.py
PYTHONPATH=src .venv/bin/python tests/body/check_operator.py
PYTHONPATH=src .venv/bin/python tests/body/check_operator.py --primitive
PYTHONPATH=src .venv/bin/python tests/body/check_rf_convergence.py
mkdir -p results/row-arena
c++ -std=c++17 -O2 tests/performance/check_row_arena.cpp -o results/row-arena/check
results/row-arena/check
PYTHONPATH=src .venv/bin/python tests/performance/check_precompiled_library.py src/vertex_lab/aot/artifacts
PYTHONPATH=src .venv/bin/python tests/performance/check_precompiled_simulation.py src/vertex_lab/aot/artifacts --grids 43 45 --worlds 8 --group-size 8
PYTHONPATH=src .venv/bin/python tests/performance/run_precompiled.py src/vertex_lab/aot/artifacts tests/robot/check_franka_grasp.py --worlds 1 --output results/production-validation/grasp-w1.json
PYTHONPATH=src .venv/bin/python tests/performance/run_precompiled.py src/vertex_lab/aot/artifacts tests/robot/check_franka_grasp.py --worlds 8 --output results/production-validation/grasp-w8.json
```

The native library check covers independent material, contact action, BVH query,
plane DAT and joint derivative oracles. The grasp check runs all 420 frames and
requires elevation and bilateral finger load in every world over frames 300–420.
Other retained checks cover Morton/query plans, contact allocation/exterior DOFs,
scan, cache growth, residual gates and DAT bookkeeping. Original
`tests/grasp`, `tests/body`, `tests/robot`, `tests/motosim` mathematical and scene
checks remain; not every historical standalone numerical test is compiler-free.

The row tests cover births/retirement, same-slot reuse, clean-row address and
rank preservation, forced growth, bounded allocation/reclaim, non-power-of-two
capacity, graph restoration and failure latching. The low-capacity allocator
fixture disables collisions deliberately; it is not a contact-coverage test.
The latest complete ordinary/near-capsule/far-capsule 1260-frame trajectory and
sparse/dense timing evidence is indexed in
`docs/records/franka-coacd-performance.md` (2026-10-14 dynamic rows).

## Whole-step timing

```sh
PYTHONPATH=src nsys profile --trace=cuda,nvtx --sample=none --cpuctxsw=none \
  --capture-range=cudaProfilerApi --capture-range-end=stop --cuda-graph-trace=graph \
  --force-overwrite=true -o results/production-validation/native-w1 \
  .venv/bin/python tests/performance/run_precompiled.py src/vertex_lab/aot/artifacts \
  tests/performance/profile_franka.py --worlds 1 --frame 144 --repeats 5 \
  --host-snapshot --output results/production-validation/native-w1.json
nsys export --type sqlite --force-overwrite=true \
  --output results/production-validation/native-w1.sqlite results/production-validation/native-w1.nsys-rep
.venv/bin/python tests/performance/nsys_graph_times.py results/production-validation/native-w1.sqlite
```

Use `--worlds 8` to measure one packed W8 batch. `--group-size` and
`--execution serial|concurrent` test independent batch scheduling with unchanged
physics. Measurements restore the same state between samples; they do not replace
full-trajectory acceptance. No manual CUDA-event timing is used here.

Contact identity replacement checks (production unified keys and32-byte history):

- `python tests/performance/check_contact_identity.py`: lifetime/feature transitions and frozen-response oracle; `ANALYTIC=1 CAPSULE=1` selects capsule coverage. `--baseline-artifacts PATH` explicitly converts only oracle inputs to the saved old ABI.
- `python tests/body/check_contact_identity_geometry.py`: pre-dedup mesh/sphere/capsule producer geometry, bitwise duplicate consistency and canonical-feature oracle.
- `python tests/performance/check_contact_identity_routes.py`: native/soft BSR, multiple worlds and repeatable graph replay.
- `python tests/grasp/check_contact_order.py` and `python tests/performance/check_contact_sources.py`: consumer order, retirement, same-slot reuse and direct BSR support.
- `python tests/motosim/check_contact_persistence.py`:44-decay lifecycle and independent normal Schur/friction/episode tests.

The retired resident-refresh experiment is removed. Its source evidence is kept offline; it is not a runtime option. The old fast package used for matched performance comparison is also an offline reference only.

`python tests/performance/check_contact_identity_index.py` checks adversarial hash collisions, duplicate producers, full-width carrier references and explicit full-table overflow; this isolated macro test uses the development compiler.

The build emits only `live_assemble`, `live_assemble_analytic` and `live_burst`.
Frozen CSR/BSR, indexed-owner, prepared-assembly and native-PCG diagnostic
entrypoints have been removed, including `--with-reference`. Independent
matrix/RF oracles remain in the current BSR tests. Historical source and traces
are retained outside the package under `results/`.
