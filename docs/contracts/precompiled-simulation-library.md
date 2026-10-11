# Precompiled simulation library

Status: precompiled runtime is implemented and is the production default. Native artifacts are installed in `src/vertex_lab/aot/artifacts` by an explicit offline build; import and simulation do not invoke the compiler. The retained build and verification commands are listed in `tests/performance/README.md`. Cold-build speed and broader device coverage remain separate acceptance requirements.

## User workflow

The user imports the installed Python package, configures a scene through the simulator API, prepares the scene, and advances the simulation. Import, scene preparation, first step, graph capture, changes in scene sizes, and additional independent worlds must not invoke the simulator kernel compiler. Scene preparation may construct topology, adjacency, allocation plans and launch descriptors; it produces data only. Existing physics, solver budgets and acceptance semantics remain unchanged.

## Build and runtime ownership

The library build owns TileLang lowering and native device compilation. It produces a bounded kernel inventory and loadable artifacts for explicitly supported GPU architectures. The runtime loads the matching artifacts and passes scene data to them. A missing artifact is a clear installation/target error, never a hidden scene-specific compilation fallback. Merely shipping a compilation cache or PTX that still requires device compilation does not establish this delivery contract.

The kernel interface owns static tile extents and operation-specific arithmetic. Scene vertex/element/body/world counts, adjacency lengths, offsets, material coefficients, contact capacities and physical timestep are runtime inputs. Scene topology and material mixtures must not become Python factory parameters that produce additional executable variants. Runtime task grouping and packing may still exploit locality. Do not encode a scene-sized loop as an unrolled kernel or enumerate Cartesian products of all feature switches.

The operation inventory must remain small and explicit. Separate phases when their useful thread ownership and peak resource demands differ; do not manufacture one enormous universal branch kernel solely to reduce kernel count. Conversely, every additional executable variant needs a concrete resource or arithmetic justification. Reuse the existing TileLang compiler and export facilities; building a custom AST/compiler layer is outside this task.

## Compilation and throughput acceptance

Fast compilation and simulation throughput are both acceptance requirements. Report cold build time without a populated cache, per-kernel lowering time and native compilation time, total artifact count/size, and incremental rebuild time after changing one numerical operation. Cache hits are not evidence of a fast cold build. Do not claim a numerical build-time bound before it is measured.

Changing scene sizes or adding new scene instances must not increase the shipped executable inventory. Verify runtime in an environment without an accessible simulator compilation toolchain, including import, scene preparation, first step and a second differently sized scene. The compiler invocation count for these runtime operations must be zero. Validate the original20x5+RF workload and W1/W8 throughput; large-scene memory traffic and small-scene launch cost remain part of acceptance. No physics/iteration reductions may mask a compilation or execution regression.

## Independent batch execution

Independent runtime batches may advance their complete timestep on separate CUDA streams. The caller stream publishes all controls/state before a single fork, and joins all batches before status checks or state publication. Each batch retains its existing internal dependencies and storage ownership. Worlds within a batch keep their reduction separation. A single batch executes directly; do not add stream/event machinery to it. The API exposes serial/concurrent batch scheduling so Nsight can compare identical work and outputs. Batch width is an execution-data/layout choice, not a scene-dependent executable inventory. Graph capture must retain the same fork/join dependencies as eager execution.

## Search execution

Partition each VT query's binary BVH into eight disjoint subtrees and each EE query into two, by the corresponding leading branches. If a leaf occurs earlier, only the all-zero remaining branch suffix owns it. Each owner uses the existing bounds/dirty tests and stackless escape traversal within its subtree. This changes traversal work distribution only: candidate eligibility, queue capacity, geometry, DAT acceptance and canonical contact ordering remain unchanged. Validate candidate multisets and the complete trajectory before replacing the sequential traversal.

## Contact lifecycle interface

Slot clear, retire, birth and finish use runtime tensor extents and packed header offsets. The operation and fixed worker tile are build choices; vertex count, capacity, color words, table extent and launch work count are runtime data. Grouped worlds must share header offsets. The clear operation has separate response-dedup storage initialization when required; the other operations share the same executable regardless of this setting.

Vertex completion assigns one world to each128-vertex block. Its integer plane/search reductions have fixed block extents independent of world count. World count increases the grid only, not a block's register or shared-memory footprint. The same128-vertex partition defines the cache guard partials. Prediction, continuation, dual update and final publication retain their original state transitions and formulas.

## Material table inputs

Material table and prior preparation receive geometry/material/element counts, packed header offsets and scale factors as runtime data. Empty material families retain dummy storage with an explicit zero active count. IDs may use the two existing storage widths; this is an ABI variant, not a scene-specialized count. Each block owns one world and a fixed element tile. Table preparation preserves the same normalization and prior formulas consumed by local assembly.

## Native dispatch

Runtime component owners request named prebuilt operations through a compiler-free factory interface. That interface binds scalar counts, tensor views and packed offsets only; it must not import device program definitions. The artifact manifest supplies argument names and executable identities for local dispatch. The explicit library build imports TileLang device programs and owns all lowering. Kernel layout choices are bounded hardware tiles; arbitrary scene sizes enter loop bounds and launch descriptors, never executable keys.

## Runtime world extent in local operators

The number of worlds is never an executable selection key. Local material and vector operators use a fixed world extent per block and a runtime world grid. Material action uses two explicitly shipped storage/layout families: a contiguous one-world buffer (one-lane tile), or a strided buffer with runtime batch extent (eight-lane tile). Independent batches may each use the same contiguous executable; arbitrary counts within a wider batch use the strided executable, including two/three-world tails. This bounded ABI choice must not generate executables for each world count. Other local stages retain their runtime-extent bindings. The8-lane tile handles arbitrary batch extents through runtime grid size and tail predicates; it is not an exact-world-count specialization. Every global access and publication masks inactive tail worlds, while shared-memory/barrier participation stays uniform. A block sees strided views of its owned tensor tile; these views neither copy nor repack storage. Vector blocks have128 threads and use the same bounded1/8 world-lane layouts. Each world owns128/world_tile units per partial; host allocation and reduction live counts use that fixed hardware partition. Actual batch extent only changes the grid and tail mask. Independent stream grouping changes descriptors and data ownership only, and reuses the same native operations. Preserve per-world residuals, RF histories and reduction ownership under all grouping choices.

## BVH growth ownership

Concurrent leaves may combine ancestor updates within a warp when they reach the same node. Merge only bounds whose original outside flag requests expansion, preserve dirty propagation from every changed leaf, and let one representative publish the union and continue upward. Non-expanding dirty leaves must not inject their padded boxes into the union. This preserves the existing monotone bounds/dirty-set result without changing candidate eligibility, motion radii, cache lifetime or geometry. Require an independent CPU bounds/dirty oracle across repeated partial growth and disabled worlds, then full-trajectory checks. Warp aggregation is an execution optimization, not a new collision algorithm.

## Mixed rigid/FEM initialization scheduling

Rigid proxy rows use one32-thread warp per row/world, with the same complete
contact incidence and plane contributions. The thread count is fixed for all
scenes and world counts. Rigid RHS/Hessian aggregation assigns one scalar to each
worker, reads proxy and joint partials in their original order, and joins before
the unchanged6x6 inverse and solver publication. This scheduling applies equally
with and without FEM; it neither changes the contact law nor adds a matrix cache.

## Surface-query ABI and conditional outer solve

Artifact ABI 2 includes packed exterior query IDs/count and collision masks in
coverage checks. Older libraries are rejected explicitly to prevent silent use
of dense vertex indexing with compact query extents. The optional absolute outer residual
gate uses prebuilt nonlinear residual/condition kernels and CUDA conditional
WHILE/IF graph nodes. Runtime construction depends on CUDA Python bindings, not a kernel
compiler. Thresholds, world counts, and graph conditional handles are runtime
inputs; no scene-dependent executable is generated.

## Planned query input

Topology preparation supplies immutable query identities and subtree intervals
to the prebuilt traversal; changing world count or topology changes data only.
The new traversal exports a QueryPlan input. Existing native artifacts without
that input remain usable as explicit numerical/performance references; dispatch
binds their declared inputs only. Missing artifacts still raise an installation
error and never trigger runtime compilation. VT world-lane packing and EE
primitive-lane packing are fixed per-operation schedules described by the search
component contract. The artifact inventory remains four query executables.
