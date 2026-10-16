# Production regressions and timing

Run from the repository root. Triangle and analytic primitive contact use the
shared production pipeline. Simulation constructs BSR+PCG directly; independent FEM VBD has been removed.

The source checkout loads `build/native/artifacts` and `build/native/pcg_artifacts`.
Installed wheels load their bundled libraries. `VERTEX_NATIVE_DIR` selects a build
root containing both directories; `VERTEX_KERNEL_LIBRARY` selects just the
TileLang library for existing comparison tools. Missing artifacts fail; runtime
compilation is disabled.

NVTX stage labels are optional: install `vertex-lab[profiling]` for Nsight runs.
Without that extra, simulation runs with no NVTX labels or NVIDIA marker library.

Build both libraries and the platform wheel together:

```sh
python -m build --wheel
# An already provisioned development environment can avoid dependency isolation:
CMAKE_BUILD_PARALLEL_LEVEL=4 .venv/bin/python -m build --wheel --no-isolation
```

The default target is sm_89; override with `-Ccmake.define.VERTEX_CUDA_ARCH=sm_XX`.
Device-local `@variants` declarations are the sole operation/variant inventory.
CMake/Ninja manages native dependencies; TileLang builds use bounded parallel
workers and source/header/toolchain fingerprints. See [build instructions](../../docs/build.md).
Full numerical/performance regressions below are separate from wheel construction.

## Core checks

```sh
PYTHONPATH=src .venv/bin/python tests/performance/check_bsr_only.py --output results/bsr-only/contract.json
PYTHONPATH=src .venv/bin/python tests/performance/check_contact_sources.py
PYTHONPATH=src .venv/bin/python tests/performance/check_row_capacity.py
PYTHONPATH=src .venv/bin/python tests/body/check_operator.py
PYTHONPATH=src .venv/bin/python tests/body/check_operator.py --primitive
PYTHONPATH=src .venv/bin/python tests/body/check_rf_convergence.py
PYTHONPATH=src .venv/bin/python tests/robot/check_joints.py
PYTHONPATH=src .venv/bin/python tests/robot/check_parallel_updates.py
PYTHONPATH=src .venv/bin/python tests/robot/check_joint_operator.py
PYTHONPATH=src .venv/bin/python tests/performance/check_row_arena.py
PYTHONPATH=src .venv/bin/python tests/performance/check_precompiled_library.py build/native/artifacts
PYTHONPATH=src .venv/bin/python tests/performance/check_storage_kernels.py
PYTHONPATH=src .venv/bin/python tests/performance/check_shared_atomic.py
PYTHONPATH=src .venv/bin/python tests/performance/check_precompiled_simulation.py build/native/artifacts --grids 43 45 --worlds 8 --group-size 8
PYTHONPATH=src .venv/bin/python tests/performance/run_precompiled.py build/native/artifacts tests/robot/check_franka_grasp.py --worlds 1 --output results/production-validation/grasp-w1.json
PYTHONPATH=src .venv/bin/python tests/performance/run_precompiled.py build/native/artifacts tests/robot/check_franka_grasp.py --worlds 8 --output results/production-validation/grasp-w8.json
```

The native library check covers independent material, contact action, BVH query,
plane DAT, maximal joint derivatives, RHS and coupled blocks. The grasp check runs all 420 frames and
requires elevation and bilateral finger load in every world over frames 300–420.
Other retained checks cover Morton/query plans, contact allocation/exterior DOFs,
scan, cache growth, residual gates and DAT bookkeeping. Original
`tests/grasp`, `tests/body`, `tests/robot`, `tests/motosim` mathematical and scene
checks remain; not every historical standalone numerical test is compiler-free.

Storage checks cover 11 dtypes, exact value bits, unaligned offsets, strided
aliases and captured replay. The shared atomic check is an offline compiler test:
it verifies shared/global OR for signed/unsigned words and relaxed/ordered updates.
For repeated identical Franka states, use `profile_scenes.py --case franka_cloth
--prefix 29 --frames 1 --repeats 40` (prefix 299 for frame 300), with an output
directory. Snapshot restoration and result export are outside the measured graph.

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
  .venv/bin/python tests/performance/run_precompiled.py build/native/artifacts \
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
- `python tests/performance/check_contact_sources.py`: consumer order, retirement, same-slot reuse and direct BSR support.
- `python tests/motosim/check_contact_persistence.py`:44-decay lifecycle and independent normal Schur/friction/episode tests.

The retired resident-refresh experiment is removed. Its source evidence is kept offline; it is not a runtime option. The old fast package used for matched performance comparison is also an offline reference only.

`python tests/performance/check_contact_identity_index.py` checks adversarial hash collisions, duplicate producers, full-width carrier references and explicit full-table overflow; this isolated macro test uses the development compiler.

The build emits TileLang assembly/PCG kernels and native tensor runtime support.
Frozen CSR/BSR, indexed-owner, prepared-assembly and native-PCG diagnostic
entrypoints have been removed, including `--with-reference`. Independent
matrix/RF oracles remain in the current BSR tests. Historical source and traces
are retained outside the package under `results/`.

HPC 设备多帧运行验收（先完成原生库构建）：

```sh
.venv/bin/python tests/performance/check_device_run.py --franka build/gpu-prepare/franka.json
```

覆盖启动时封禁 CPU 回读／同步／逐帧物理与控制分发、设备错误停止、容量与 reset、跨流连续发射、串行／并发 world 与嵌套 outer 条件循环，以及完整 Franka45 420 帧抓取。轨迹与摘要只在运行完成后显式导出。

GPU 初始化 oracle：

```sh
.venv/bin/python tests/performance/check_gpu_preparation.py
```

覆盖设备排序、扫描、位模式去重、稳定中位数 BVH／层级／parents、VT 孤立点 Morton 与 EE 子树编排、异构物性和原 BSR ABI／贡献顺序、PCG 分块。生产准备禁止下载表；仅允许固定长度的容量／错误元数据。CPU oracle 仅在测试中。

`PYTHONPATH=src .venv/bin/python tests/performance/check_model_preparation.py` 检查参考矩阵、稳定 hinge 编号、质量和弯曲系数、接触面积及分组、四面体边界、物理空间排列、单位和多个物体，并封禁准备过程下载物理表。multiworld 核对同输入共享静态计划、不同材料分开、矩阵值和接触历史独立及 reset。
