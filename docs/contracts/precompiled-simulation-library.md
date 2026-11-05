# Precompiled simulation library

Status: precompiled runtime is implemented and is the production default. CMake/scikit-build-core emits artifacts into `build/native/` and installs them into the platform wheel; import and simulation do not invoke the compiler. The retained build and verification commands are listed in `tests/performance/README.md`. Cold-build speed and broader device coverage remain separate acceptance requirements.

## User workflow

The user imports the installed Python package, configures a scene through the simulator API, prepares the scene, and advances the simulation. Import, scene preparation, first step, graph capture, changes in scene sizes, and additional independent worlds must not invoke the simulator kernel compiler. Scene preparation may construct topology, adjacency, allocation plans and launch descriptors; it produces data only. Existing physics, solver budgets and acceptance semantics remain unchanged.

## Build and runtime ownership

2026-10-14 用户授权构建方案前四步。设备程序在定义旁声明支持的静态变体和编译策略；参数名和默认值由真实函数签名提取。该声明是唯一构建清单，不在运行时导入设备模块，不另设手写注册表。动态场景尺寸、物理参数和容量不形成编译键。

CMake/Ninja拥有TileLang导出和原生后端构建的依赖关系，scikit-build-core负责wheel安装。原生后端共享库通过tilelang.contrib.cc构建，工具包库目录通过tilelang.contrib.nvcc查询；CMake保留工具包版本、头文件与链接库的依赖检查。contrib仅在离线构建时导入，不进入模拟运行时。构建输出位于build目录；已安装包从包内产物目录加载。缺少声明要求的产物、架构或ABI不匹配均报错；不隐式JIT，不生成缺内核的纯Python发布包。源码、公共设备宏、头文件、编译策略和工具链版本参与失效判断。

接触、模型、装配和求解所有者分别准备自己需要的场景数据与调用实参。AOT加载器不计算任务数量、不读Field布局、不分配场景张量、不修改张量视图。删除kernel_api及旧工厂兼容接口。必要的视图/标量适配属于调用者的数据准备；不能改变浮点算式、GPU参数顺序、同步边界或设备工作量。既有GPU编译选项和298项TileLang变体首先保持一致。

本次不实施conda/发布CI，也不开展新发布平台及完整数值/性能验收；只做重构和构建本身所需的静态、接口与产物检查。未来发布验收仍遵守下文要求，不能把构建成功视为已完成发布认证。

## Compilation and throughput acceptance

Fast compilation and simulation throughput are both acceptance requirements. Report cold build time without a populated cache, per-kernel lowering time and native compilation time, total artifact count/size, and incremental rebuild time after changing one numerical operation. Cache hits are not evidence of a fast cold build. Do not claim a numerical build-time bound before it is measured.

Changing scene sizes or adding new scene instances must not increase the shipped executable inventory. Verify runtime in an environment without an accessible simulator compilation toolchain, including import, scene preparation, first step and a second differently sized scene. The compiler invocation count for these runtime operations must be zero. Validate the original20x5+RF workload and W1/W8 throughput; large-scene memory traffic and small-scene launch cost remain part of acceptance. No physics/iteration reductions may mask a compilation or execution regression.

## Independent batch execution

Independent runtime batches may advance their complete timestep on separate CUDA streams. The caller stream publishes all controls/state before a single fork, and joins all batches before status checks or state publication. Each batch retains its existing internal dependencies and storage ownership. Production creates one runtime batch per world; independent batches share immutable preparation data when their inputs match. A single batch executes directly; do not add stream/event machinery to it. The API exposes serial/concurrent batch scheduling so Nsight can compare identical work and outputs. Batch width is an execution-data/layout choice, not a scene-dependent executable inventory. Graph capture must retain the same fork/join dependencies as eager execution.

## Search and contact lifecycle interfaces

Search topology, bounds, query ownership and candidate publication follow
[runtime search](runtime-search.md). The AOT layer supplies its declared operations;
it does not maintain a second search algorithm or choose reference implementations.

Contact clear, retirement, birth and publication follow
[contact storage](contact-storage.md). Tensor extents, packed offsets, capacities
and work counts are runtime inputs. Worlds share immutable layouts where valid,
not writable history. Missing fields or artifacts fail during preparation.

## Material table inputs

Material table and prior preparation receive geometry/material/element counts, packed header offsets and scale factors as runtime data. Empty material families retain dummy storage with an explicit zero active count. IDs may use the two existing storage widths; this is an ABI variant, not a scene-specialized count. Each block owns one world and a fixed element tile. Table preparation preserves the same normalization and prior formulas consumed by local assembly.

## Native dispatch

`Struct` 的字段形状与 dtype 同时用于编译期声明和准备期分配；派生维度由组件计算一次。`RuntimeBatch.stack_worlds` 统一完成批次存储与各 world 视图绑定。PCG／材料阶段使用准备好的输入，不再沿主循环传递未被读取的整组张量。上述操作不在 graph replay 中重新执行。

用户授权的仓库结构化接口：组件拥有自己的数据结构及其张量布局声明。相同字段组由同一个定义提供主机成员和编译期参数声明；设备程序和数值宏通过该结构访问字段，避免逐层重复平铺传参。结构只在 Python 准备或编译展开时存在，设备仍使用现有平坦 ABI；不引入设备指针表、数据重打包、运行时 TileLang 导入、额外同步或 kernel。运行时绑定在准备阶段按产物参数名解析一次；场景变化只更新数据。结构化改写保留仍被消费字段的参数顺序、维度和 dtype，保持数值顺序和既有状态所有权。允许删除无消费者的参数及不可达的旧求解分支；只用于推导尺寸的旧张量改为显式尺寸标量，并同步更新编译声明和调用者，不保留兼容参数。

材料准备只为当前PCG支持的膜和弯曲生成系数、历史及索引；四面体材料在准备前明确拒绝，不分配其旧求解表或历史。公开四面体网格几何构造独立保留。机械重复的分量存储用循环表达。按普通排版维护源码。编译器展开只影响生成形式，不改变浮点计算顺序或内核阶段；源码和展开后语义需分别验证。

Runtime component owners request named prebuilt operations through a compiler-free factory interface. That interface binds scalar counts, tensor views and packed offsets only; it must not import device program definitions. The artifact manifest supplies argument names and executable identities for local dispatch. The explicit library build imports TileLang device programs and owns all lowering. Kernel layout choices are bounded hardware tiles; arbitrary scene sizes enter loop bounds and launch descriptors, never executable keys.

## Runtime world extent in local operators

The number of worlds is never an executable selection key. Local material and vector operators use a fixed world extent per block and a runtime world grid. Material action uses two explicitly shipped storage/layout families: a contiguous one-world buffer (one-lane tile), or a strided buffer with runtime batch extent (eight-lane tile). Production independent batches use the same contiguous executable. The strided executable remains part of the low-level multiworld operator ABI and is covered by packed-world tests, including two/three-world tails; it is not an alternative Simulation grouping policy. This bounded ABI choice must not generate executables for each world count. Other local stages retain their runtime-extent bindings. The8-lane tile handles arbitrary batch extents through runtime grid size and tail predicates; it is not an exact-world-count specialization. Every global access and publication masks inactive tail worlds, while shared-memory/barrier participation stays uniform. A block sees strided views of its owned tensor tile; these views neither copy nor repack storage. Vector blocks have128 threads and use the same bounded1/8 world-lane layouts. Each world owns128/world_tile units per partial; host allocation and reduction live counts use that fixed hardware partition. Actual batch extent only changes the grid and tail mask. Independent stream grouping changes descriptors and data ownership only, and reuses the same native operations. Preserve per-world residuals, RF histories and reduction ownership under all grouping choices.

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

Artifact ABI 3 retains packed exterior query IDs/count and collision masks in
coverage checks. Older libraries are rejected explicitly to prevent silent use
of dense vertex indexing with compact query extents. The optional absolute outer residual
gate uses prebuilt nonlinear residual/condition kernels and CUDA conditional
WHILE/IF graph nodes. Runtime construction uses the precompiled TVM FFI device backend, not a kernel
compiler. Thresholds, world counts, and graph conditional handles are runtime
inputs; no scene-dependent executable is generated.

## Query input ABI

Topology preparation supplies query identities and subtree intervals as device
data. World count and topology do not create new executable keys. The selected
operation's manifest declares all required inputs; missing inputs or mismatched
artifact ABI are errors. Historical libraries may be used by explicit offline
comparison tools, never as a runtime fallback.

## Native storage and streams

用户授权使用 TileLang 随带的原生 TVM runtime 替代 torch，并明确禁止 DLPack 互操作。原生 TVM Tensor 负责持久显存分配与数据复制，直接传入预编译内核；通过 Tensor::as_strided 创建保留所有权的元数据视图，不新增设备分配或重打包。Python 未暴露的原生视图／地址接口由离线构建的薄层导出，不引入 GPU 计算 kernel。运行时不导入 tilelang 或 tvm 编译器。

基本流创建、释放、同步使用 TVM runtime；图捕获、条件图、回放和销毁由原生 TVM FFI 扩展集中管理。所有设备调用使用同一个当前流上下文。单 batch 不增加事件或同步，图捕获前准备所有分配和参数。生产代码不再依赖 Torch 的张量、流、图或分析标记；CPU 诊断显式导出 NumPy。模型和 Simulation 的现有用户接口保留。

测试、示例和诊断工具也不直接使用 Torch；GPU 夹具使用原生 Tensor，参考计算／断言使用 NumPy，内核输入快照使用 NPZ 数组与 JSON 元数据。仅保留用户明确接受的 TileLang 上游离线编译依赖，不在项目中另行依赖 Torch 或 torch-c-dlpack-ext。运行检查显式禁止 Torch 和编译器导入。

## HPC 准备与执行边界（2026-10-15）

模型派生计算、设备输入布局和稀疏计划在 GPU 准备，输出直接保留设备存储；主机仅解析原始输入、配置资源、分配与绑定并提交命令。不得把设备表完整下载到主机进行去重、排序、索引构建或控制计算后再上传。容量精确分配所需的初始化计数应单独定义为准备元数据，不是每轮状态导出；所有临时空间在图捕获前准备。数据相关的排序、扫描和分组属于 GPU 准备接口；不以 Python 遍历数据实现。

隐式 Tensor→NumPy 转换禁止；主机导出仅可显式调用。正常物理计算与控制保持设备状态，既有 outer 数值阶段及同步边界不因准备迁移而增加。真实文件输入／结果输出保留主机边界；独立 CPU 数学 oracle 不作为生产计算路径。

GPU preparation uses fixed block sorting before global stable merge passes. Kernel tile extent is a hardware choice, not an input-dependent executable key. Tail sentinels participate in barriers but never access key storage; original row index resolves equal keys. Sort and refit fusion must preserve the old exact output and be verified against independent CPU oracles before performance acceptance.

GPU storage fill and strided copy use precompiled TileLang kernels with runtime extents and element strides. Each contiguous or at-most-two-dimensional view is one launch; original value bits, pointer offsets and padding are preserved without temporary device storage. Contiguous copies retain the TVM runtime copy interface. Higher-rank noncontiguous views retain the existing decomposition into lower-rank views. Runtime dispatch never imports the compiler, including the first allocation and graph capture.

2026-10-16 用户授权以TVM接口隐藏CUDA后端。TVM已有的设备属性与显存查询
直接使用其runtime接口。主机graph生命周期、条件节点、TVM缺失的驻留资源属性由离线构建的
TVM FFI runtime扩展拥有。存储计算归预编译TileLang库。
Python不导入cuda-bindings，不公开CUDA枚举、节点结构或裸graph销毁调用。
原生graph对象拥有图和执行实例，异常捕获应结束捕获并释放未完成对象，禁止回放
未成功实例化的图。保留原流依赖、GPU条件WHILE/IF与同一GPU调用顺序；
不得增加CPU逐步循环或设备同步，不改变物理数值kernel。底层CUDA实现仍是平台后端，
此迁移不声称去掉CUDA依赖或实现跨硬件移植。设备intrinsic继续归AOT后端所有。

NVTX是可选性能工具依赖，不是模拟安装依赖。安装profiling extra时保留阶段标记；
未安装时trace只执行原计算，不加载NVIDIA标记库。profiler采集开关仍只供显式
诊断使用。原生张量视图和GPU执行顺序保持；全设备同步仅作为显式诊断接口，
不能用单流同步冒充全设备等待。

2026-10-16 后续授权：预编译TileLang存储操作允许替代原生填充/带pitch复制，
条件是位模式、步长、边界与当前流语义保持，且性能比较通过。维度、步长和
填充值是运行数据，dtype为有限编译变体；不能在第一次填充或图捕获时编译。
shared位图合并允许使用验证正确的TileLang原子接口，保持更新前后的block屏障。
同步清理必须按执行所有权：batch子流已join至调用流后仅等待该流；DeviceRun
结果读取等待最后一次launch的流。不得删掉跨流依赖，也不得新增每帧CPU控制。
诊断工具若需要全设备等待，保留明确的全设备接口，不改变其语义。

2026-10-16 用户授权common/aot/model源码删减：公共逐元素准备操作允许共用
编译期工厂和类型声明，删除重复实现及不可达工具。工厂只在离线编译展开，
保持每个原操作的参数顺序、计算顺序、线程布局、边界和零长度处理；不得增加
设备动态分派、指针表、中间数据搬运、运行阶段或主机数值计算。模型与物理
接口保留；不以移动源码或压缩排版达成删减。

## Distribution validation

The source distribution contains maintained source, build inputs, public docs,
examples and regression fixtures. Local build/results/data directories are excluded; historical documents remain
separate from current contracts and never enter the runtime wheel. Tests must not require untracked local fixtures.
The wheel includes only the complete manifest-owned kernel and runtime libraries;
installation validates all inputs before changing the destination and removes
unreferenced files from the owned artifact directories. Runtime dependencies are
part of the manifest, not optional stale artifacts. No compiler fallback is added.
Release verification runs the installed wheel outside the checkout with explicit
artifact overrides removed, checks the imported package path, blocks compiler and
Torch imports, and exercises device capture/replay plus reset.

### Single contact state storage

Stable slots own mesh contact geometry and AL history. Do not allocate the old packed contact payload or parallel lambda/stiffness arrays; diagnostics read the slot owner directly. Packed header indices of surviving fields stay fixed; removed entries are unassigned reserved slots, not compatibility buffers. Only triangle incidence (area) and contact interval workspace remain in packed storage. Final health checks inspect accepted positions and velocity; contact force/stiffness finiteness remains checked at the existing slot update, not by scanning unused mirrors.

Artifact ABI 4 removes unsupported tetrahedral material tables and unused contact
mirrors and the retired DAT preparation/relaxation variants. All surviving packed header numbers remain fixed. Libraries from older
ABIs must be rejected before loading; source and packaged kernels ship together.
Contiguous leading-axis views come from the component buffer schema, without
intermediate flatten/reshape aliases. Shared prediction arithmetic is expanded
in its existing kernels; no extra launch or synchronization is introduced.

Runtime batches own their preparation and vertex-completion objects directly.
The dual-state owner invokes material preparation and the sole PCG without a
second groups/stages registry or a temporary solver-shaped placeholder. Legacy
World.state stage dispatch is removed; prescribed targets remain inputs to the
normal prediction/DAT pipeline. Diagnostic-only DAT variants do not ship as
production artifacts; tests bind the maintained geometry/preparation interfaces.

2026-10-28: A partial offline build must preserve the operation signatures of every unbuilt executable. Regenerating all schemas while retaining old binaries is invalid. A full build replaces the manifest inventory with exactly the current declarations; retired variants are not compatibility backends.

安装器和运行加载器共用产物文件完整性检查；文件必须是清单目录下的本地basename，内容必须符合清单SHA256。它只验证既有构建产物，不参与场景准备、kernel选择、设备计算或运行时编译。

kernel的参数类型由预声明dataclass提供，字段只定义一次。设备计算直接使用该记录，不在每个kernel内部先调用arguments构造匿名容器再展开；平铺原生ABI由编译边界一次生成。运行流程只调用已绑定的具名程序/字段，不传operation字符串或阶段字符串执行分派。该接口替换保持原参数声明次序、GPU布局与算术。

原生库从同一构建清单生成具名、类型化的dataclass导出和类型声明。外部符号标签只出现在加载边界；各组件直接使用具名导出，不接受操作名/阶段名字符串。导出不绑定场景参数，不改变kernel ABI，不引入JIT或新增GPU工作。生成物缺失应显式要求重建，不回退到字符串路由。

A shared kernel input record declares each argument's type once. The compilation
boundary expands dataclass field annotations into the native flat ABI. Kernel
factories must not repeat those fields in a second binding/assignment list.
