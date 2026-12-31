# Extending a simulation

A new domain joins the existing World lifetime. Before implementing it, identify
its physical degrees of freedom, state owner, contact representation, work queues,
fixed geometry and reactions in this table. Update the tests in the same change.

| Responsibility | Owner and extension point | Required invariant |
| --- | --- | --- |
| Model and domain | SceneCfg compiles named assets into Model | Compiling a scene twice shares no mutable World state. Multiple MPM materials share one grid and fluid assets share one MAC domain per World. |
| State and memory | `core.state` defines the host binding protocol. World publishes live state and owns its clock. | A write survives replay. Partial reset affects only selected worlds. Do not keep a second mutable copy of device history. |
| Topology | Model defines fixed FEM connectivity and rod tube geometry. RodState owns section state. | Geometry uses its compiled size. Capacity changes preserve World identity and invalidate stale captures. |
| Collision | `interactions.contact` binds searches using `core.geometry` predicates | Keep VT and EE coverage, preserve conservative particle frontiers and check swept fluid particles. |
| Assembly and solve | `solver.assembly` supplies material terms. Solver consumes the operator and preconditioner. | Preserve physical DOFs, reaction and moment arms. Rod uses six DOFs and section PCR, MPM uses matrix-free stiffness and sparse contact. |
| Scheduling | `execution.scheduler` assigns each World a MeshBudget. The budget computes worker counts. | Width limits parallelism only. One worker must drain the same queue. Standalone execution uses width one. |
| Execution | Simulation coordinates World steps, streams and graph lifetime | Serial, concurrent and captured work agree within numerical tolerance. Retire stale captures before replay. |
| Backend | `backend.aot` builds CuTe kernels and loads manifest entries. The backend owns device primitives. | No runtime compilation or private artifact loaders. The optional external ACCD reference has its own ABI. |

ST-FLIP advances a partitioned pressure solve against moving boundaries and
transfers impulse back to the solid. Solid DAT does not jointly constrain liquid
particles. Do not assume a monolithic nonpenetration guarantee.

## Ownership contract

[Tach](../../tach.toml) defines the allowed imports and public interfaces.
The [dependency graph](ownership.mmd) is generated with
`kcutedsl arch-graph -o docs/contracts/ownership.mmd`. Each build runs `tach check --exact` over all production packages, including
type-only dependencies, and applies kCuteDSL lint and strict audit to operator
packages discovered by `kernel.py`. The full gate
`cmake --build build/cmake --target kcutedsl_check` runs strict CI over
`src/enjade` and `tests`, including host modules and runtime tests.
Resolve undeclared dependencies and private imports at the owner.

The backend keeps the complete AOT inventory private. Each cached accessor
in `backend.aot.dispatch` returns one typed kernel group. The visibility
rules in `tach.toml` specify which consumers can import it. For example, FEM
can call the rod kernels. Only the solver can import `solver_kernels`. These
are static Python import boundaries. They do not verify runtime aliasing.

| Owner | Exclusive writes | Borrowed inputs | Forbidden references |
| --- | --- | --- | --- |
| SceneCfg and Model | Build named entities and store initial conditions | MJCF, URDF, validated archives | Active World, execution or solver |
| Simulation | Publish Worlds, execution plans and generations | Compiled Model | Material or contact history copies |
| World | Bind domains and interactions for one generation, advance one clock | Compiled layouts | Another World's mutable state |
| RigidDomain | Poses, twists, affine motion | Body specification | Other domains, World, interactions, solver, scheduler |
| FEMDomain | Tet, shell and Cosserat section motion and plastic history | Rest operators | Other domains, World, interactions, solver, scheduler |
| MPMDomain | Particle state, material history and transfer grid | Bulk, particle, sheet or line specifications | Other domains, World, interactions, solver, scheduler |
| FluidDomain | MAC state, pressure and particle advection | ST-FLIP specification | Other domains, World, interactions, solver, scheduler |
| Contact | Witnesses, multipliers and friction history | Geometry and motion views | Concrete domains, solve or scheduling handles |
| Joint | Joint targets, constraints and multipliers | Body kinematics and reaction views | Concrete domains, solve or scheduling handles |
| FluidCoupling | Boundary history, trial impulses and reactions | Boundary motion and prebound force receivers | Concrete domains, solve or scheduling handles |
| ExecutionPlan | Budget, queues, streams, graphs, recordings | Bound operators and whole-frame advance | Concrete material classes or device buffer ownership transfers |
| Solver | Linear system, preconditioner, PCG scratch, DAT and line search | Mathematical operands and rows | World, Simulation, domain or interaction instances |
| Backend | Device storage, AOT inventory, launch ABI | Explicit capabilities and stream | Any physics or execution module |

Only the API composes concrete owners. Domains publish named local ranges and
committed motion. An entity has exactly one owner. A contact representation
does not create another entity. Solid assembly consumes a direction once per
outer iteration. The sole caller of the resident solve is the outer schedule.
The accepted anchor commits once. Fluid retries restore one checkpoint and
return only the residual impulse. Capture and eager execution use the same
plan. Reset restores selected state in place. Layout changes publish a fresh
generation only after validating all affected owners. Failure restores all
old bindings. A stale graph cannot replay.

Classify modules before implementation. Put each device operator in
a sealed kCuteDSL package. A shared primitive belongs in common.py with
`@common_kernel`. Host composition contains no device definitions. Its public
surface is subject to Tach, host DbC and typing. Only the cooperative barrier
uses device CUDA. External ACCD is a comparison oracle outside the simulator.

The solver's MPM embedding and staggered fluid positions are intermediate
values. A full public read overlays the committed particle span. Named reads
and capture use the same frame-time view. Rod download may refresh diagnostics
without writing to the compiled model. A recorder owns only its outputs.

A kCuteDSL operator has a frozen KernelSpec and a CuteKernel. Declare access
in AotSpec and in the corresponding GMem views. No allocation or compilation
in replay. Scratch belongs to the existing World, solver or capture lifetime.
Register only actual specializations. Native compilation, the Python call
protocol and the install manifest consume the same inventory. Shared scatter
must use a hardware atomic. The cooperative grid barrier in
backend/grid_sync.cu is the one native CUDA device bridge.

## Solid contact models

`World.contact_models` is a frozen set of [ContactModel](../../src/enjade/interactions/contact/__init__.py)
members resolved when the World binds its geometry. It describes enabled
contributions, independently of which contacts are touching in a frame.
One pair can use several models. The search and response kernels still
batch compatible work together.

| ContactModel | Contribution | DAT source |
| --- | --- | --- |
| `VT`, `EE` | Vertex–triangle and edge–edge geometry | Candidate |
| `ANALYTIC` | Primitive and convex geometry, including mesh counterparts | Candidate |
| `PLANE` | Fixed plane response | Plane |
| `MPM_POINT` | Embedded material point on an existing query | Embedded |
| `PP` | Swept particle pairs across MPM fields and nonlocal pairs on folded lines or sheets | Embedded |
| `MPM_IMPLICIT` | Section self-contact, inter-field forces and external grid pressure | None |

`ContactModel.dat` describes how the model contributes a motion limit when DAT
is used. Analytic proxies share the VT tree. An embedded MPM point uses
the existing mesh, analytic or plane row. Neither needs a duplicate query.
Bulk, sheet and line material laws share these MPM contact models.
The implicit response follows point assembly so the point can claim an
already covered normal. It contributes to the PCG displacement that DAT
checks, without adding a separate inequality for the implicit boundary.

## Host interfaces

The [scheduler protocols](../../src/enjade/core/capabilities.py) describe
the members used by the binding and frame paths. Implement them structurally.
Keep independently owned concrete classes separate with
`typing_extensions.disjoint_base`. Annotate each reference with the narrowest
type the consumer needs. For example, `World.rod` accepts a `RodState` and
fluid feedback borrows a prebound section launch. A standalone `CudaRod` owns its
controller and can never occupy the state slot in checked code.
CMake runs mypy before AOT discovery. Every default build also runs the
`host_contracts` target with mypy, the architecture scan and CrossHair before compilation, even when
native artifacts are current. Scheduler protocols are type-only. kCuteDSL checks domain and interaction bindings during setup.
[Binding declarations](../../tests/typing/state_contract.py) check the actual
World and solver slot types. Python callers that bypass the build do not get
signature checks. Live layout validation, transactional rollback and graph
invalidation remain part of the runtime.

### Static dispatch coverage

Run `python tests/contact_matrix.py --csv` to inspect the finite cases.
The default build uses `--types` to check slot types and method signatures
directly with mypy. An exhaustive match covers primitive plane sampling.
Tach checks module boundaries for runtime, deferred and type-only imports.
Keep the allowed graph and public interfaces in `tach.toml`. Material code sees the
narrow scheduling protocols. The checker inspects the common dispatch site
without trying to infer object ownership from the spelling of a method call.

The contact checker reads the production `SHAPE_KINDS` and `ROUND_PRIMITIVES` tables and source
ASTs without importing the simulation or launching kernels. A new scene field, primitive, motion mode or joint kind
requires updating the declared axes. Check the declared geometry capabilities against the separate CuTe selectors.

Use `Model.sample_layout` for named reads and recordings and `Model.material_slice`
for packed vertex ranges. Each MPM particle owns one contact sample
at the same local index.
A body's `collision_shapes` lists primitives then convex parts. Its mesh faces
come from `collision_surface`. Round-only kernels share `has_nonround_geometry`.

The static matrix factors material laws by their exposed geometry before
crossing FEM layout, rod, grid layout, rigid geometry, joint and plane presence
with fluid mode, editable walls and conservation. Rows describe planner
availability, including rejected combinations. Frame checks restrict host
reads and geometry rebinding. MPM lines and sheets use particle samples.
The material matrix checks these layouts alongside bulk particles and pressure.
Use `python tests/contact_matrix.py --csv` to inspect the rows.

The contact matrix checks both operand orders and reports each symmetric pair
once. The joint matrix varies both motion modes, both shape kinds, the
joint type and whether connected bodies may collide. When adjacency removes
the only mesh pair, the scalar solve retains joint and plane limits without
requiring a contact tree. The matrix distinguishes prescribed motion, explicit rejection and candidate
routes. Each cell uses one configuration. Dynamic rigid DAT can bind a single moving body without a joint. The fluid boundary includes planes, rigid shapes and exposed MPM particles.
Both six-coordinate and affine rigid predictors receive fluid impulses.
The mesh BVH excludes internal MPM pairs. Snow and sand share a velocity
field. Other MPM entities own separate fields on the same grid. Sheets and
lines can split overlapping stencils locally. The [MPM contact matrix](../mpm-lite-usage.md#implicit-grid-contact)
distinguishes motion limits from force response.

A rejection
applies to that configuration only. Distance predicates, VT/EE scanning,
joint eligibility, frame scheduling, solver bindings and fixed connectivity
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
   resident launch. Capacity changes rebind the affected operands.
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

- [Material coupling](../../src/enjade/execution/scheduler/materials.py) receives
  a SolidFrame with only advance(). The [outer scheduler](../../src/enjade/execution/scheduler/outer.py)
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
  The current two templates exercise four solid combinations and 31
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
  directly on controlled vertex paths. A float64
  reference checks all vertex–triangle and edge–edge combinations at the start,
  midpoint and end. Every required identity must appear in the search queue
  and the packed DAT rows. Conservative extras are allowed. This checks
  detection through row creation. Same-domain filtering, analytic shapes,
  fluid walls, continuous-time guarantees and the final response need separate
  checks.
- [Physics checks](../../tests/contracts/test_physics.py) discover public grid
  materials, compare bulk histories to isolated updates and check impulse
  balance on oblique liquid impacts. Line cases cover sliding, approach, twist,
  separation and mixed-scene reset. Crossing sheets check director isolation.
- [Resident state checks](../../tests/contracts/test_resident_state.py) exercise resident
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

FEM uses fixed element connectivity, collision surfaces and CSR rows.
Plastic return updates material history
on the original mesh. Connected Cosserat rods allocate fixed section state and collision
rings at initialization. Fluid boundaries reuse the same connectivity on reset. The
production frame does not initiate fracture. MPM particle separation and
ST-FLIP transport do not edit FEM connectivity.

## Choosing a check

| Question | Where to put the contract | How a violation fails |
| --- | --- | --- |
| Who may publish a batch, change a World slot, allocate a graph or compile a kernel? | [AST rules](../../tests/architecture/test_architecture.py) | The CPU job identifies the module and line. Add a failing snippet for each new rule. |
| Is a binding snapshot type compatible with its restore method? | [Static protocol cases](../../tests/typing/state_contract.py) and [state layout checks](../../src/enjade/core/state.py) | mypy checks call sites and rejects obsolete expected errors. Layout checks reject missing and unclassified fields. |
| Does a deterministic integer policy respect its resource bounds? | Typed PEP 316 preconditions and postconditions in [MeshBudget](../../src/enjade/core/budget.py) | CrossHair checks the methods directly. CMake requires a confirmation for every postcondition, including new ones. Counterexamples, timeouts and skipped conditions fail. |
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
PYTHONPATH=src python -m crosshair check --report_all --per_condition_timeout 8 src/enjade/core/budget.py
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
| Topology storage, failed reset, stale handles, schedule and graph invalidation | test_resident_state, test_mesh_schedule, test_runtime_ownership |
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
`python -m pytest tests/contracts/test_resident_state.py`.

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
