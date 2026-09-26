# vertex_lab

Independent TileLang deformable simulation with per-color DAT. Numerical device work uses TileLang; Python constructs scenes and schedules work, Torch owns device storage, and viser displays/controls the simulation. No Newton or Warp runtime dependency. Moto/Newton production repositories are unchanged.

## Continuous simulation

```sh
.venv/bin/python scripts/simulate.py --scene cloth --viser
.venv/bin/python scripts/simulate.py --scene tet --steps 180 --output results/tet-run
.venv/bin/python scripts/simulate.py --scene cloth --worlds 8 --steps 240 --output results/cloth-worlds-run
```

`--dt` is the physical substep duration; `--substeps` and `--sweeps` are explicit budgets. The default is 1/240 s, one substep, ten sweeps. `--no-graph` runs the same complete pipeline without graph capture. `--capacity` bounds both geometric candidates and contacts per world; overflow raises and invalidates the step, never silently discards contacts. Output directories must be new. Install the optional `viewer` dependency if viser is unavailable.

The viewer starts paused at localhost:8080. Run, single-step and reset operate on real dynamic state. Select a world/free vertex, enable drag and move the transform handle to apply an explicit spring force; the GUI also changes material stiffness. Physics advances independently of the 30 Hz mesh publication rate. Interactive forces are optional and absent in headless tests.

`Model.mesh` builds membrane/tet/bending reference data and material coloring; tetrahedral boundary surfaces are generated automatically when omitted, with no default surface stiffness on a volume mesh. Per-element coefficients remain independently owned by each world. `Model.save/load` stores a scene NPZ; `--model path.npz` loads it. `Simulation`, `World.set_targets`, `set_forces`, `update_material`, `update_contact` and `Simulation.replace_world` are the runtime interfaces. Targets/forces are held over each public step. Replacement rebuilds topology/coloring/storage and cold-starts contact history in that world; it does not implement a fracture or plasticity law.

The pipeline includes prediction, TileLang VT/EE/static-plane collision detection, contact geometry/history/CSR refresh, original per-color local/DAT/apply and dual, and velocity completion. Compatible worlds batch integration, each BVH refit level, queries, contact preparation/history and solve stages. Topology, materials, settings and state remain independent; incompatible layouts use separate groups. Fixed-capacity graph capture includes detection and evolving contact counts and is invalidated on topology replacement. Device overflow/nonfinite checks remain active.

`Simulation` now defaults to conservative search reuse and prepared DAT reference geometry. Coverage is checked on device every refresh; each escaped vertex invalidates only its incident pairs, which are rediscovered before contact evaluation without limiting motion. Unaffected pair identities persist. Per-color displacement-dependent DAT and per-sweep contact/history updates remain. `pipeline="split", search_reuse=False, local_dat=False` selects the original oracle; `cache_slack` controls search coverage only (default1mm), and `cache_capacity` controls checked per-world pair buffers (two banks for retaining unaffected pairs). The cache is rebuilt at physical prediction and after topology replacement. No cross-platform execution or successful-grasp claim follows. Measurements, storage costs and unresolved physical failures are recorded in [local search results](docs/records/local-search-results.json).

```bash
.venv/bin/python tests/check_collision_reuse.py
.venv/bin/python scripts/compare_material_cache.py --kind collision --worlds 1 8 --output results/collision-paired-new.json
bash scripts/profile_runtime_worlds.sh results/reuse-profile-new --worlds 1 8 --sweeps 50
```

`Simulation` and both simulation CLIs now default to `pipeline="compact2"`: two workers per vertex/world, compact FP16 geometry/parameter storage, FP32 arithmetic and original per-color DAT. Material values, positions and contacts remain independent per world. Dynamic contact caches refresh every sweep; material edits, reset and topology replacement rebuild affected plans/graphs. The runtime binds its existing FP32 world-major state directly, so earlier standalone local-only performance is not a complete-runtime speed claim. Per-color apply writes only the current color and DAT candidate endpoints; prediction publishes all vertices. Tile layout conversion produces vector Q16 stores. The matched Nsight comparison reduced apply median time from 6.947 to 2.218 ms and full GPU substep time from 38.684 to 34.783 ms (8 worlds, 50 sweeps); see [apply evidence](docs/records/compact-apply-results.json). See the [component contract](docs/contracts/compact-local.md) and [integration evidence](docs/records/compact-runtime-results.json).

The selected CUDA local kernels use TileLang’s six-block residency hint and submit the generic branch first. Coloring remains unchanged; the verified six-color bound and lightweight certificate test are documented in [coloring results](docs/records/dsatur.md).

`pipeline="split"` explicitly selects the original FP32 oracle. Older scheduling/fusion diagnostics require this or their explicit pipeline and are not defaults. `fused_history=True` retains fused dual/history/next-reference completion. Complete 50-sweep latency and long-run grasp quality remain separate validation targets; see [current profile record](docs/records/full-pipeline-profile.md).

[Runtime contract](docs/contracts/runtime.md) · [math](docs/math/runtime.md) · [validation and limitations](docs/records/runtime.md)

```sh
.venv/bin/python tests/check_runtime.py --output results/runtime-check.json
.venv/bin/python tests/check_runtime_interfaces.py
.venv/bin/python scripts/diagnose_runtime_boundary.py --output results/boundary-new.json
```

Native reference comparison (run the exporter in Newton's environment only):

```sh
.venv/bin/python scripts/diagnose_runtime_boundary.py --output results/boundary-reference.json --model-output results/boundary-model.npz
/home/harper/Apps/newton/.venv/bin/python scripts/export_runtime_newton.py --model results/boundary-model.npz --output results/native-boundary --steps 8
.venv/bin/python tests/check_runtime_reference.py --model results/boundary-model.npz --reference results/native-boundary/first-sweep.npz --output results/reference-check.json
```

The active detector uses per-world spatial median trees, tightly refitted at physical prediction and conservatively grown for dirty features during solves; history lookup uses a complete-identity hash index. Topology replacement rebuilds that world's trees and clears history. Tree construction is currently on the CPU; severe deformation can reduce query efficiency. Full enumeration/linear history remain explicit test oracles only. Planar DAT is not CCD. The near-edge 50-sweep thickness issue also occurs in local Newton and remains open.

Original 6603-vertex soft-finger scene, preserved materials/colors/root motion:

```sh
/home/harper/Apps/newton/.venv/bin/python scripts/export_grasp_scene.py --output data/original-grasp-v3
.venv/bin/python tests/check_runtime_search.py
.venv/bin/python tests/check_runtime_batch.py
.venv/bin/python tests/check_grasp_contacts.py
.venv/bin/python tests/check_grasp_prepared_sweep.py
.venv/bin/python tests/check_grasp_worlds.py
.venv/bin/python scripts/simulate_grasp.py --frames 204 --sweeps 100 --output results/grasp-new
.venv/bin/python scripts/analyze_grasp.py --run results/grasp-new
.venv/bin/python scripts/bench_runtime_search.py --output results/search-new.json
.venv/bin/python scripts/runtime_resources.py --output results/resources-new.json
```

The exporter runs only in the native environment; runtime remains independent of Newton/Warp. Native DAT epsilon/gamma, separate plane coefficients, static prediction queries and root assignment timing are exported explicitly. Generic scenes retain swept prediction by default. Full 204-frame execution is verified, but both TileLang and the recorded local Newton run contain inverted tets and lack bilateral loaded hold; neither is certified successful grasp physics. The former serial preparation path reached approximately150–161 world-substeps/s across1–8 worlds. Batched preparation and the pre-inversion velocity diagnosis are recorded in [runtime follow-up](docs/records/runtime.md); physical grasp and long-run reproducibility remain unverified. [Original search/dynamics evidence](docs/records/runtime-search-results.json).

## Earlier kernel experiments

The following recipes/evidence concern prepared native states and progressively replaced implementations. They exclude collision/time integration unless explicitly stated. Current active numerical helpers are TileLang; handwritten CUDA remains only as a legacy oracle. [Per-color contract](docs/contracts/per-color.md) and [kernel record](docs/records/per-color.md).

## Reproduce

Requires an existing CUDA-enabled Torch installation, CUDA compiler, and a GPU supporting cooperative launches. The tested environment uses Python 3.11, Torch 2.13.0+cu130, TileLang 0.1.14 and nvcc 13.3 on sm_89. The selected 24-block grid must be checked against residency on other GPUs.

```sh
uv venv --python /home/harper/miniconda3/bin/python --system-site-packages .venv
uv pip install --python .venv/bin/python --no-deps -r requirements-kernel.txt
.venv/bin/python scripts/smoke_grid.py
```

Real-state exports require the original local Newton experimental environment and scene. They are read-only inputs, not bundled dependencies or official upstream Newton behavior:

```sh
OPENBLAS_NUM_THREADS=1 /home/harper/Apps/newton/.venv/bin/python scripts/export_newton_probe.py --output data/native-probes
/home/harper/Apps/newton/.venv/bin/python scripts/export_dat_oracle.py data/native-probes
/home/harper/Apps/newton/.venv/bin/python scripts/export_force_oracle.py data/native-probes/probe_156/sweep.npz
.venv/bin/python tests/check_dat.py data/native-probes
.venv/bin/python tests/check_forces.py data/native-probes/probe_156/sweep.npz
for f in 56 110 156; do
  .venv/bin/python scripts/check_sweep.py data/native-probes/probe_$f/sweep.npz --output results/final-check$f --blocks 24 --threads 256 --lanes 8
  .venv/bin/python scripts/benchmark.py data/native-probes/probe_$f/sweep.npz --output results/final-latency$f --blocks 24 --threads 256 --lanes 8 --repeats 501
done
.venv/bin/python scripts/inspect_resources.py results/final-check56 --output results/final-resources
.venv/bin/python scripts/summarize.py
```

Generated kernels, captures, raw timings and environments are ignored by Git. Compact verified evidence and source hashes are committed. No remote is configured. Numerical source attribution is in [THIRD_PARTY.md](THIRD_PARTY.md).

## Throughput experiments

After exporting the inputs above:

```sh
.venv/bin/python tests/check_sparse.py
.venv/bin/python tests/check_schedules.py
.venv/bin/python scripts/throughput.py data/native-probes/probe_56/sweep.npz data/native-probes/probe_110/sweep.npz data/native-probes/probe_156/sweep.npz --output results/throughput-final --configs base striped320 --methods split fused owned owned_refresh --batch 32 --repeats 201 --single-repeats 101 --core-repeats 301
```

Each throughput graph executes 96 prepared real-state work items sequentially, restoring state on the device before each one. The restore cost is included; there is no host synchronization between work items. `core_latency_gpu_us` separately times one sweep with restores outside the interval. `owned_refresh` rebuilds DAT endpoint membership on the GPU every item, matching the original scene's per-sweep candidate refresh requirement. It still excludes collision detection itself.

`scripts/trace_stages.py` supports Nsight Systems CUDA-graph node tracing; `scripts/read_trace.py` summarizes the exported SQLite trace. `scripts/profile_admin.sh` profiles warmed kernels with Nsight Compute; temporary administrator privileges may be needed for counters. It never changes driver settings. Profiling is run separately from throughput timing. The endpoint builder uses 26,412 bytes of **dynamic** shared memory; pass `--dynamic-shared-bytes 26412 --threads 256 --blocks 1 --modes 9` when inspecting its resources. Output directories must be new for each run.


## Tile-expression experiment

The current pure TileLang local path passes the captured-state checks but is slower: approximately 184 µs per device-restored prepared sweep, versus 143 µs for matched split and 141 µs for existing fusion. It remains an independent experiment. See [tile evidence](docs/records/tile-results.json).

```sh
for kind in 0 1 2 3; do
  .venv/bin/python scripts/check_tile.py data/native-probes/probe_156/sweep.npz --kind "$kind" --output "results/tile-component-final-$kind"
done
.venv/bin/python scripts/check_tile_branches.py data/native-probes/probe_56/sweep.npz data/native-probes/probe_110/sweep.npz data/native-probes/probe_156/sweep.npz --output results/tile-branches
.venv/bin/python scripts/bench_tile.py data/native-probes/probe_56/sweep.npz data/native-probes/probe_110/sweep.npz data/native-probes/probe_156/sweep.npz --samples 201 --output results/tile-final
.venv/bin/python scripts/tile_resources.py results/tile-final
```

The local tile requires validated packed adjacency indices and a color capacity covering every color. Partial tiles and CSR tails have explicit masks; compiler-inserted automatic memory checks are disabled because that pass stalled on these indirect expressions. Hardware counters and full dynamic simulation are outside this comparison.


## Cross-color residency

`resident.py` keeps owned vertex state in shared memory across all colors, with explicit publication for remote readers and original per-color DAT. Matched uncached/full-publication/boundary-publication variants isolate reuse from the ownership change. Actual global-memory request reduction is verified, but current net gains are small and the existing fusion remains faster; see [evidence](docs/records/resident-results.json).

```sh
.venv/bin/python scripts/bench_resident.py data/native-probes/probe_56/sweep.npz data/native-probes/probe_110/sweep.npz data/native-probes/probe_156/sweep.npz --plans spatial24 balanced24 balanced48 --trace --samples 201 --batch-rounds 32 --output results/resident-final-v2
.venv/bin/python scripts/tile_resources.py results/resident-final-v2 --resident
```

Requires SciPy for the static balanced partition. The benchmark checks native color traces, whole outputs and visibility-mask reset/rebuild before timing. Metadata refresh is charged to `sparse+refresh`; construction, input reordering and upstream collision/contact preparation are outside GPU timings. `profile_resident_admin.sh` separately collects warmed memory counters using the same temporary profiling privileges as prior experiments, without changing driver settings. Generated sources, samples and reports stay under ignored `results/`.


## Staged tile dataflow

`tile_sweep.py` preserves the original striped vertex jobs, uses named packed fields, and reuses partial storage between material and contact stages. Optional compact gathered position tiles can be reloaded every color or retained with complete current-color/DAT-endpoint refresh. The `-map` variants also stage the index map in shared memory. This remains an experiment; no production default is changed.

```sh
.venv/bin/python scripts/check_staged.py data/native-probes/probe_56/sweep.npz data/native-probes/probe_110/sweep.npz data/native-probes/probe_156/sweep.npz --output results/staged-components-final
.venv/bin/python scripts/bench_staged.py data/native-probes/probe_56/sweep.npz data/native-probes/probe_110/sweep.npz data/native-probes/probe_156/sweep.npz --variants direct reload retain reload-map retain-map --trace --samples 201 --batch-rounds 32 --output results/staged-final
.venv/bin/python scripts/tile_resources.py results/staged-final --resident
```

The current driver handles eight colors in one striped work wave; the benchmark rejects oversized color counts. Gather plans are tied to the complete material/contact topology and must be rebuilt on changes. CPU plan construction and upload are outside GPU timings and reported separately; their current cost is unsuitable for per-sweep use. Timings separate local color-3 solves, single sweeps, and batches of 96 device-restored inputs. They do not measure dynamic simulation or grasp success. Resource inspection reproduces the recorded ptxas register-usage setting.

## Local code-generation diagnosis

The staged experiment now materializes the four indirect incidence IDs with `T.alloc_var`; numerical helpers and work mapping are unchanged. `diagnose_local.py` reconstructs the prior source from commit `a1f109c` and applies isolated expression edits, preserving an exact old/new comparison. The driver saves generated Python, CUDA, disassembly, correctness checks and interleaved timings. The original result and remaining gap at that point are in [evidence](docs/records/local-codegen-results.json); the parity follow-up below supersedes its performance conclusion.

```sh
.venv/bin/python scripts/diagnose_local.py data/native-probes/probe_56/sweep.npz data/native-probes/probe_110/sweep.npz data/native-probes/probe_156/sweep.npz --variants tile bind-incidence --colors 0 1 2 3 4 5 6 7 --samples 301 --sweeps --output results/local-isolate-final
.venv/bin/python scripts/check_staged.py data/native-probes/probe_56/sweep.npz data/native-probes/probe_110/sweep.npz data/native-probes/probe_156/sweep.npz --modes direct --output results/local-isolate-components
```

## Parity and portability follow-up

The staged TileLang experiment now reuses per-color vertex metadata and applies DAT through contiguous component tiles, with compiler-inferred fragment layouts. On the same CUDA workload it reaches approximately manual performance: single-sweep medians118.8/117.7/131.8µs versus119.8/118.8/133.1µs. Prepared-workload throughput is within1% across two matched repeats; no stable p99 advantage. Existing CUDA launch parameters remain fixed. See [results and target limitations](docs/records/parity-results.json).

```sh
.venv/bin/python scripts/diagnose_local.py data/native-probes/probe_56/sweep.npz data/native-probes/probe_110/sweep.npz data/native-probes/probe_156/sweep.npz --variants bind-incidence apply-inferred --colors 0 1 2 3 4 5 6 7 --samples 301 --sweeps --output results/parity-repeat
.venv/bin/python scripts/check_staged.py data/native-probes/probe_56/sweep.npz data/native-probes/probe_110/sweep.npz data/native-probes/probe_156/sweep.npz --modes direct --output results/parity-components-repeat
.venv/bin/python scripts/check_targets.py --output results/target-features-repeat
```

The target probe generates source only. Metal/WebGPU component application lowers, but minimal reduction and actual local assembly fail in this installed wheel due to missing target reduction implementations. DAT/dual helpers and whole-sweep cooperative synchronization remain CUDA-specific. No Metal/WebGPU runtime or complete portable solver is claimed. Further thread/warp/block tuning is outside the current direction.

## CUDA numerical helper replacement

The active staged path now expresses local solving, DAT and dual entirely with TileLang numerical operations. It imports no handwritten CUDA source; the legacy CUDA kernels remain explicit oracles. `tile_backend.py` contains current-device compile options and cooperative synchronization. `tile_contact_stages.py` supplies separate DAT/apply/dual dispatches without a grid barrier. Runtime adaptation to other platforms is outside this change.

Matched single-sweep medians are118.6/117.0/131.1µs versus118.7/117.4/132.0µs before replacement; performance is approximately retained. See [current-GPU evidence](docs/records/contact-tiles-results.json).

```sh
.venv/bin/python scripts/bench_contact_tiles.py data/native-probes/probe_56/sweep.npz data/native-probes/probe_110/sweep.npz data/native-probes/probe_156/sweep.npz --samples 201 --output results/contact-tiles-repeat
.venv/bin/python scripts/check_contact_edges.py data/native-probes/probe_56/sweep.npz --output results/contact-edge-repeat
```

The benchmark pins the previous driver/math at `b2ba1b3`, checks native color states, DAT and dual, and compares manual/previous/current implementations. Existing `check_staged.py` checks the unchanged material/contact laws with the two named math externs normalized to their equivalent language intrinsics. No cross-platform tests are run or claimed.

Runtime timing uses Nsight Systems only: no per-stage CUDA timing events. The guarded wrapper captures matched NVTX samples, exports SQLite, and summarizes GPU activity spans and overlapping kernel statistics. Kernel names may be identical; resource signatures are reported for explicit stage attribution. Historical CUDA-event reports remain evidence only. Run without other GPU workloads:

```bash
bash scripts/profile_runtime_worlds.sh results/runtime-profile-new --worlds 8 --sweeps 50
.venv/bin/python scripts/trace_grasp_velocity.py --output results/velocity-trace-new.json
.venv/bin/python scripts/plot_grasp_velocity_trace.py results/velocity-trace-new.json --output results/velocity-pulses-new.png
```

The velocity trace preserves the original driver and solver. It reports boundary energy jumps, tet/contact forces and a same-input substep replay; it does not introduce a driving correction. `--source` selects a separate repository checkout for reference diagnosis; `VERTEX_LAB_SOURCE` provides the same selection for stage profiling.

## Independent-world throughput

`tile_worlds.py` batches the unchanged local/DAT/apply/dual stages over independent world buffers, with dispatch dependencies instead of cooperative grid barriers. `bench_worlds.py` compares serial fusion, separate-stream fusion, all-world stage batching, and stage batching in groups of eight worlds. Group size is not a thread/warp setting. All methods are submitted as one CUDA graph per batch; there is no CPU wait between colors.

```sh
.venv/bin/python scripts/bench_worlds.py data/native-probes/probe_56/sweep.npz data/native-probes/probe_110/sweep.npz data/native-probes/probe_156/sweep.npz --worlds 1 2 4 8 16 32 64 --samples 151 --output results/world-repeat
```

Scaling uses independent copies of state110; heterogeneous states and group tails are checked against native outputs. These are prepared world-sweeps, not physical timesteps. Reset-inclusive throughput reaches about13k world-sweeps/s at8 worlds; at64 worlds, groups of8 achieve8.66k versus6.12k for separate-stream fusion. Each world currently has separate input data, read-only during the measured sweep; this does not imply unchanged topology or material state over a simulation. [Full metrics, resources and limitations](docs/records/world-throughput-results.json).

## Experimental material linearization

`Simulation(..., pipeline="linearized")` prepares each element once per sweep and applies the full material coupling through factored element operators across colors. Contact/inertia and per-color DAT remain current. This changes the nonlinear iteration; the default remains native VBD. See the [experiment](docs/contracts/linearized-material-experiment.md), [equation](docs/math/linearized-material.md) and [evidence](docs/records/runtime.md).

```sh
.venv/bin/python tests/check_linearized.py
.venv/bin/python tests/check_linearized_small.py
.venv/bin/python tests/check_linearized_lifecycle.py
.venv/bin/python scripts/evaluate_linearized.py
.venv/bin/python scripts/compare_material_cache.py --kind linearized --worlds 1 8 --repeats 15 --output results/linearized-paired.json
```

`pipeline="element_assembly"` keeps that same affine material equation and one vertex update. It generates final force/diagonal contributions while each element's geometry is local, then performs only indexed compensated summation into vertex outputs. Full neighbor coupling remains factored. Topology replacement rebuilds independent world plans. The explicit `FullElementAssembly` comparison emits the whole canonical matrix; `--assembly-full` selects it in the paired benchmark. Neither changes the native default or adds strong local iterations. See the [assembly contract](docs/contracts/element-assembly-experiment.md) and [measurements](docs/records/element-assembly-results.json).

```sh
VERTEX_TEST_PIPELINE=element_assembly .venv/bin/python tests/check_linearized.py
VERTEX_TEST_PIPELINE=element_assembly .venv/bin/python tests/check_linearized_small.py
VERTEX_TEST_PIPELINE=element_assembly .venv/bin/python tests/check_linearized_lifecycle.py
.venv/bin/python tests/check_element_assembly_worlds.py
.venv/bin/python scripts/compare_material_cache.py --kind element_assembly --material-baseline linearized --worlds 1 8 --repeats 21 --output results/element-assembly-paired-linearized.json
```
