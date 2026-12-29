# Extending a simulation

A new domain joins the existing World lifetime. Before implementing it, identify
its physical degrees of freedom, state owner, contact representation, work queues,
topology changes and reactions in this table. Update the tests in the same change.

| Responsibility | Owner and extension point | Required invariant |
| --- | --- | --- |
| Model and domain | SceneCfg and Model build named assets | Compiling a scene twice shares no mutable World state. Multiple MPM materials share one grid and fluid assets share one MAC domain per World. |
| State and memory | common.state defines the host binding protocol. World publishes live state and owns its clock. | A write survives replay. Partial reset affects only selected worlds. Do not keep a second mutable copy of device history. |
| Topology | model.topology_change commits edits to the existing World | MeshBudget sizes reserves. Restore shared device writes and bindings on failure. Retire captures when layouts change. |
| Collision | contact owns the search and geometric predicates | Keep VT and EE coverage, preserve conservative particle frontiers and check swept fluid particles. |
| Assembly and solve | assembly supplies material terms. Solver consumes the operator and preconditioner. | Preserve physical DOFs, reaction and moment arms. Rod uses six DOFs and section PCR, MPM uses matrix-free stiffness and sparse contact. |
| Scheduling | _schedule.execution assigns each World a MeshBudget. policy computes worker counts. | Width limits parallelism only. One worker must drain the same queue. Standalone execution uses width one. |
| Execution | Simulation coordinates World steps, streams and graph lifetime | Serial, concurrent and captured work agree within numerical tolerance. Retire stale captures before replay. |
| Backend | aot builds CuTe kernels and loads manifest entries. common owns device primitives. | No runtime compilation or private artifact loaders. The optional external ACCD reference has its own ABI. |

ST-FLIP advances a partitioned pressure solve against moving boundaries and
transfers impulse back to the solid. Solid DAT does not jointly constrain liquid
particles. Do not assume a monolithic nonpenetration guarantee.

## Host interfaces

The [scheduler protocols](../../src/enjade/solver/_schedule/contracts.py) describe
the members used by the binding and frame paths. Implement them structurally.
Keep independently owned concrete classes separate with
`typing_extensions.disjoint_base`. Annotate each reference with the narrowest
type the consumer needs. For example, `World.rod` accepts a `RodState` and
`FlowState.rod` points to the same state. A standalone `CudaRod` owns its
controller and can never occupy either slot in checked code.
CMake runs mypy before AOT discovery. Every default build also runs the
`host_contracts` target with mypy, the architecture scan and CrossHair before compilation, even when
native artifacts are current. The scheduler protocols are type-only.
[Binding declarations](../../tests/typing/state_contract.py) check the actual
World and solver slot types. Python callers that bypass the build do not get
signature checks. Live layout validation, transactional rollback and graph
invalidation remain part of the runtime.

### Static dispatch coverage

Run `python tests/contact_matrix.py --csv` to inspect the finite cases.
The default build uses `--types` to check slot types and method signatures
directly with mypy. An exhaustive match covers primitive plane sampling.
Import Linter checks direct dependencies on solver kernels, including lazy
imports. Keep the allowed graph in `pyproject.toml`. Material code sees the
narrow scheduling protocols. The checker inspects the common dispatch site
without trying to infer object ownership from the spelling of a method call.

The contact checker reads the production `SHAPE_KINDS` and `ROUND_PRIMITIVES` tables and source
ASTs without importing the simulation or launching kernels. A new scene field, primitive, motion mode or joint kind
requires updating the declared axes. Check the declared geometry capabilities against the separate CuTe selectors.

Use `Model.sample_layout` for named reads and recordings and `Model.material_slice`
for packed vertex ranges. MPM stores point slots followed by skin slots.
Use `point_count` and `skin_count` in contact order.
Particle indices can differ from sample indices.
A body's `collision_shapes` lists primitives then convex parts. Its mesh faces
come from `collision_surface`. Round-only kernels share `has_nonround_geometry`.

The static matrix factors material laws by their exposed geometry before
crossing FEM layout, rod, grid layout, rigid geometry, joint and plane presence
with fluid mode, editable walls and conservation. Each admitted scene is
crossed with every topology target and operation. Rows describe planner
availability, including rejected combinations. The topology matrix
identifies the internal FEM corner-partition operation. It checks frame
and local publication routines for host reads and geometry rebinding.
Use `python tests/contact_matrix.py --csv` to inspect the rows.

The contact matrix checks both operand orders and reports each symmetric pair
once. The joint matrix varies both motion modes, both shape kinds, the
joint type and whether connected bodies may collide. When adjacency removes
the only mesh pair, the scalar solve retains joint and plane limits without
requiring a contact tree. The matrix distinguishes prescribed motion, explicit rejection and candidate
routes. Each cell uses one configuration. Dynamic rigid DAT can bind a single moving body without a joint. The fluid boundary includes planes, rigid shapes and exposed MPM particles.
Both six-coordinate and affine rigid predictors receive fluid impulses.
The solid search omits internal pairs of the same MPM velocity field.
All MPM materials share one velocity grid. Grid contacts use local DAT when required. A rejection
applies to that configuration only. Distance predicates, VT/EE scanning,
joint eligibility, frame scheduling, solver bindings and topology dispatch
are checked separately. The checks inspect selected branches and call sites.
They cannot establish numerical convergence or prove end-to-end contact.

Run `python -m pytest --long tests/test_mixed_dat.py::test_only_connected_pair`
to exercise each joint matrix entry with at least one moving endpoint on
the GPU. Every case checks graph completion and finite poses. Cases with a
dynamic endpoint also check contact publication against the adjacency
policy. The default suite runs a small mesh and capsule subset.

### Sparse material rows

The material plan owns the upper-triangle row offsets in geometric vertex
order. A change in active grid size only changes the mapping to solver rows.
Mesh assembly uses a tiled traversal. Compact assembly looks up each FEM
column within its geometric row and leaves contact-only blocks to contact
assembly. Both sum the same element factors.

MeshBudget selects the resident sparse row width at bind time. Mesh and
mixed products share block multiplication and transpose handling. Grid
scatter products accumulate atomically alongside the sparse rows. The
standalone mesh solver caches assembled blocks in shared memory.

### Binding a solver

1. Build the physical state and allocate assembly buffers for each World.
   Bind section operations to the RHS and optional grid layout once.
2. In the scheduler, collect the section and grid tensor views into
   `ResidentOperands`. PCG receives these arguments and `AssemblyData`.
   A change of iteration budget replaces scratch space and rebinds the
   resident launch. A topology change rebuilds the affected operands.
3. Let the outer scheduler dispatch `solver.pcg.solve()`. Material kernels
   contribute to the system and consume the accepted step. Keep Simulation,
   execution, solver and graph handles on the scheduling side.
4. Keep the World registered at its original index. Stage bindings for the
   edited environment and record undo data for writes to live storage.
   Publish the event only after the solver, interfaces and requested capture
   have succeeded. Restore shared buffers and host bindings on failure.
   A geometry edit uses the live GPU BVH until a full reset. Only static
   layouts export immutable candidate tables during graph preparation.
5. Keep frame callbacks and solver operands for unchanged worlds. For
   synchronous multi-world steps, MeshBudget groups concurrent frames by
   the CUDA connection budget. A layout change records only the group
   containing the edit. Independent groups retain their executable graphs.
   A change of global controls invalidates the whole capture. All workers
   join the caller stream before state readback.

Type checking rejects incompatible assignments and multiple inheritance
across disjoint roots. It cannot see every dynamic assignment, closure or
weak reference. The [ownership test](../../tests/contracts/test_ownership.py)
traverses live Python objects on the GPU test host, including callbacks,
before and after rebinding. It reports the path to each forbidden owner.
This traversal runs outside production. It covers the instantiated fixtures
and does not inspect native pointers or arbitrary external Python objects.

## Shared behavior

Run `python -m pytest -q tests/contracts` on a CUDA host with current AOT
artifacts. The CPU workflow checks types, resource ownership, settings and
state transactions on Python 3.11 and 3.12. It does not execute CUDA.

- [Material coupling](../../src/enjade/solver/_schedule/materials.py) receives
  a SolidFrame with only advance(). The [outer scheduler](../../src/enjade/solver/_schedule/outer.py)
  owns direction solves for eager, adaptive and captured execution. Assembly
  provides branch work. The scheduler invokes PCG and handles mesh recovery
  inside the selected branch. The type check rejects direct PCG access through
  the material protocol.
- The [test fixture](../../tests/contracts/bindings.py) checks published
  World order, peer identity, execution width, material storage isolation,
  assembly, effective settings and preconditioners after solver updates.
  It does not intercept frames, graph recording or kernel calls.
- [Frame checks](../../tests/contracts/test_frames.py) enumerate subsets of
  populated mappings and tuples from small [scene inputs](../../tests/contracts/scenes.py).
  The current two templates exercise four bonded solid combinations and 31
  combinations of cloth, rod, grid, fluid and rigid bodies. Solids compare eager and captured
  positions and velocities against each other and check displacement against
  free fall. Mixed scenes compare serial and concurrent state across selective
  resets. Supply a valid small input
  for a new group. The grid uses a static rigid boundary when a rod or fluid
  would otherwise require affine body coordinates. These are scheduling and
  isolation checks. Individual impact cases exercise reaction forces. Reusing existing stages needs no per-domain route test.
  Standalone runs and device-internal behavior still need dedicated coverage.
- [Mesh pair coverage](../../tests/contracts/test_pair_coverage.py) enumerates
  cross-domain pairs in the shared fixture and exercises the Hybrid DAT search
  directly on controlled vertex paths, including meshes with reserved FEM corners. A float64
  reference checks all vertex–triangle and edge–edge combinations at the start,
  midpoint and end. Every required identity must appear in the search queue
  and the packed DAT rows. Conservative extras are allowed. This checks
  detection through row creation. Same-domain filtering, analytic shapes,
  fluid walls, continuous-time guarantees and the final response need separate
  checks.
- [Physics checks](../../tests/contracts/test_physics.py) discover public grid
  materials, compare rotated and reordered shared histories to isolated
  updates and check linear and angular impulse balance on oblique liquid impacts.
- [Topology checks](../../tests/contracts/test_topology.py) exercise resident
  storage, selective reset, capture and iteration budgets across worlds.
  [Volume FEM checks](../../tests/test_tet_plasticity.py) verify the J2 return
  and plastic history. [MPM checks](../../tests/test_mpm_separation.py)
  cover overlapping and disjoint particle supports.
- [Lifecycle checks](../../tests/contracts/test_lifecycle.py) generate sequences
  of recapture and reset. Faults injected during binding, storage
  validation and budget changes must preserve the live run and recording.
- [Transaction checks](../../tests/contracts/test_state.py) verify successful
  commits and reverse-order rollback without requiring a GPU. These run in CI.

Keep material-specific physics, native interop and cross-stream regressions
when the shared checks cannot observe their failure modes.

### Local topology storage

MeshBudget reserves FEM corner, surface and row capacity before stepping.
An internal device edit partitions the incidence of selected vertices,
updates affected faces, edges, hinges and assembly rows, and splits
mass and force by rest measure. The child inherits velocity, targets,
contact thickness and constraints. Element plastic history stays in place.
The update does not choose a failure direction or move the surfaces apart.

The production frame has no failure stage, damage capture or automatic
split. TODO: redesign FEM and rod failure separately from data publication.
Define the accepted-state input, local contact-history invalidation and
admissible initialization of coincident surfaces before enabling it.
Keep global connectivity passes, World replacement and CPU decisions
out of the time step. MPM and ST-FLIP transport stay independent.

## Choosing a check

| Question | Where to put the contract | How a violation fails |
| --- | --- | --- |
| Who may publish a batch, change a World slot, allocate a graph or compile a kernel? | [AST rules](../../tests/architecture/test_architecture.py) | The CPU job identifies the module and line. Add a failing snippet for each new rule. |
| Is a binding snapshot type compatible with its restore method? | [Static protocol cases](../../tests/typing/state_contract.py) and [state layout checks](../../src/enjade/common/state.py) | mypy checks call sites and rejects obsolete expected errors. Layout checks reject missing and unclassified fields. |
| Does a deterministic integer policy respect its resource bounds? | Typed PEP 316 preconditions and postconditions in [MeshBudget](../../src/enjade/solver/_schedule/policy.py) | CrossHair checks the methods directly. CMake requires a confirmation for every postcondition, including new ones. Counterexamples, timeouts and skipped conditions fail. |
| Can a sequence of operations break an invariant? | Hypothesis in [state transactions](../../tests/contracts/test_state.py), [topology and budget properties](../../tests/architecture/test_policy.py) and [settings validation](../../tests/architecture/test_settings.py) | The runner shrinks the input. Keep a minimal regression with @example if a specific boundary must always run. |
| Does execution preserve physical and lifecycle behavior? | Extend the existing GPU cases below with the relevant capability. | Compare live state, forces and replay under matched settings. |

Use one check per property. For example, CrossHair checks that a worker count
stays within the device share. Hypothesis changes the grid reserve and checks
that the physical contact workload stays fixed. A GPU test constrains the
implementation to one worker and compares coverage. These checks address
different failure modes. Do not attach Python decorators to CuTe kernels or
introduce host synchronization for a contract.

AST checks cover direct syntax, relative imports, import aliases and simple
assignments. They cannot resolve arbitrary reflection or prove runtime ownership.
The inventory includes lazy imports and omits TYPE_CHECKING branches. Package
cycles can arise from lazy scene construction and AOT build discovery. Review
the specific dependency before moving code. CrossHair's confirmation applies
to the encoded Python property under its preconditions and symbolic model.
It does not verify compiled device code.

## Change workflow

Run the following from the checkout using the Python 3.11 or 3.12 CPU environment in
[the CI job](../../.github/workflows/runtime-state.yml).

```sh
python tests/architecture/test_architecture.py
python tests/contact_matrix.py --types
python -m pytest --noconftest tests/contracts/test_state.py tests/architecture -q
PYTHONPATH=src python -m crosshair check --report_all --per_condition_timeout 8 src/enjade/solver/_schedule/policy.py
```

The inventory reports current files visible to Git including new files, excludes
missing files and counts physical lines including comments. Generate it again
after moving a module. The diagram counts distinct imported names per module,
including deferred dependencies. A new owner requires a documented reason,
a negative case and removal of the old publication path.

For GPU changes, build current AOT artifacts and run the applicable acceptance
cases on a CUDA host. The hosted CPU job does not certify GPU behavior.

| Capability | Regression suites |
| --- | --- |
| ABD and FEM control, selective reset, replay and error recovery | test_episode_reset, test_runtime_ownership, test_rigid_geometry |
| Named FEM, Rod, MPM and ST-FLIP together, state writes, clocks, shared domains and one-worker coverage | test_solid_system |
| Topology storage, failed reset, stale handles, schedule and graph invalidation | test_mixed_topology, test_mesh_schedule, test_runtime_ownership |
| Solid contact and reaction, swept thin plates, pressure impulse and torque | test_dat, test_mpm_coupling, test_stflip |

For a new domain, extend the mixed scene and exercise the relevant transfer
and reaction cases. Recheck fixed-input time per step with the same GPU, AOT target,
solver settings and initial state. Investigate repeatable regressions above
3 percent. Report numerical differences even when timing passes.

## Local GPU acceptance

Run pytest against the current native artifacts locally or over SSH.
The default suite includes contract and numerical tests. Only `--perf`
enables GPU measurements, even when `--long` is set. Use a fresh output
directory and an idle device. Without `--perf-out`, pytest uses temporary storage.

```sh
python -m pytest
python -m pytest tests/contracts --long --junitxml=/tmp/enjade-contracts.xml
python -m pytest tests/performance --perf --perf-out=/tmp/enjade-diagnostics
ENJADE_PERF_BASE=/path/to/built/baseline python -m pytest tests/performance --perf --long --perf-out=/tmp/enjade-paired
```

The extended run raises the state-machine budget
from 6 examples of up to 5 operations to 50 of up to 20 and expands the optional performance sweep. Hypothesis shrinks failures and replays
its local example database. Preserve the failure output and add minimized
public operations to [the replay corpus](../../tests/regressions) for durable
cross-version coverage. Run a saved case with
`python -m pytest tests/contracts/test_topology.py`.

With `--perf` and `ENJADE_PERF_BASE`, the same harness starts separate processes for each checkout,
alternating order. The baseline stays read-only. Each process warms up once
and records five CUDA event windows of 12 steps. Initial states must agree
exactly. End states use float tolerances. For velocities recovered from
positions the RMS allowance includes one float32 position spacing divided
by dt and the pointwise allowance includes one per step. Invalid timings,
nonfinite state and changed budgets fail before a speed comparison.

After five pairs, any median slowdown above 3% extends the run to nine pairs.
A median above 5% with at least eight ratios above 1.03 fails. Other medians
above 3% warn. Inspect `summary.json`, per-process metrics and
`inputs.json` for errors, raw timings, settings, GPU and source/artifact hashes.
Memory warnings flag any sampled increase above 10% plus 16 MiB. Device
free-memory deltas include other allocations and can miss transient peaks.

The performance test writes `diagnostics.json` from an independent eager FEM
contact step and a mixed step. Refresh, assembly, solve and finish
(including recovery and DAT acceptance) use CUDA events. The fixed update
count comes from observed solve calls times the fixed inner budget. The
residual is the final workspace norm. These observations include probe costs
and do not enter the timing verdict.
