# Production regressions and timing

Run from the repository root. Production is native triangle contact, VBD or
20×5 dual-state PCG with RF. No experimental installer is required.

The local precompiled library is installed in `src/vertex_lab/aot/artifacts`.
Import, scene preparation and simulation use it by default. `VERTEX_KERNEL_LIBRARY`
can explicitly select another compatible build; missing artifacts fail rather
than silently compiling. The local artifacts target sm_89 and are Git-ignored.
To reproduce the complete retained operation inventory offline:

```sh
PYTHONPATH=src .venv/bin/python -m vertex_lab.aot.build \
  --output src/vertex_lab/aot/artifacts --architecture sm_89 \
  --selection configs/aot/production.json
```

The selection contains operation/ABI choices, not scene or world counts. TileLang
and nvcc are build dependencies only. Incremental build supports `--only NAME`.

## Core checks

```sh
PYTHONPATH=src .venv/bin/python tests/performance/check_precompiled_library.py src/vertex_lab/aot/artifacts
PYTHONPATH=src .venv/bin/python tests/performance/check_precompiled_simulation.py src/vertex_lab/aot/artifacts --grids 43 45 --worlds 8 --group-size 8
PYTHONPATH=src .venv/bin/python tests/performance/run_precompiled.py src/vertex_lab/aot/artifacts tests/robot/check_franka_grasp.py --worlds 1 --output results/production-validation/grasp-w1.json
PYTHONPATH=src .venv/bin/python tests/performance/run_precompiled.py src/vertex_lab/aot/artifacts tests/robot/check_franka_grasp.py --worlds 8 --output results/production-validation/grasp-w8.json
```

The native library check covers independent material, contact action, BVH query,
plane DAT and joint derivative oracles. The grasp check runs all 420 frames and
requires elevation and bilateral finger load in every world over frames 300–420.
Other retained checks cover Morton/query plans, contact allocation/exterior DOFs,
scan, cache growth, residual gates, DAT bookkeeping and local reuse. Original
`tests/grasp`, `tests/body`, `tests/robot`, `tests/motosim` mathematical and scene
checks remain; not every historical standalone numerical test is compiler-free.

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
