# Precompiled simulation library

Status: precompiled runtime is implemented and is the production default. CMake/scikit-build-core emits artifacts into `build/native/` and installs them into the platform wheel; import and simulation do not invoke the compiler. The retained build and verification commands are listed in `tests/performance/README.md`. Cold-build speed and broader device coverage remain separate acceptance requirements.

## User workflow

The user imports the installed Python package, configures a scene through the simulator API, prepares the scene, and advances the simulation. Import, scene preparation, first step, graph capture, changes in scene sizes, and additional independent worlds must not invoke the simulator kernel compiler. Scene preparation may construct topology, adjacency, allocation plans and launch descriptors; it produces data only. Existing physics, solver budgets and acceptance semantics remain unchanged.

## Build and runtime ownership

2026-10-14 用户授权构建方案前四步。设备程序在定义旁声明支持的静态变体和编译策略；参数名和默认值由真实函数签名提取。该声明是唯一构建清单，不在运行时导入设备模块，不另设手写注册表。动态场景尺寸、物理参数和容量不形成编译键。

CMake/Ninja拥有TileLang导出和原生CUDA构建的依赖关系，scikit-build-core负责wheel安装。构建输出位于build目录；已安装包从包内产物目录加载。缺少声明要求的产物、架构或ABI不匹配均报错；不隐式JIT，不生成缺内核的纯Python发布包。源码、公共设备宏、头文件、编译策略和工具链版本参与失效判断。

接触、模型、装配和求解所有者分别准备自己需要的场景数据与调用实参。AOT加载器不计算任务数量、不读Field布局、不分配场景张量、不修改张量视图。删除kernel_api及旧工厂兼容接口。必要的视图/标量适配属于调用者的数据准备；不能改变浮点算式、GPU参数顺序、同步边界或设备工作量。既有GPU编译选项和298项TileLang变体首先保持一致。

本次不实施conda/发布CI，也不开展新发布平台及完整数值/性能验收；只做重构和构建本身所需的静态、接口与产物检查。未来发布验收仍遵守下文要求，不能把构建成功视为已完成发布认证。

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
