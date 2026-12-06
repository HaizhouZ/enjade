# PCG：装配与求解

当前生产只保留动态接触 BSR 装配和压缩系数 PCG 求解，遵循 [local solve](local-only-pcg.md)。原冻结 CSR/BSR、indexed owner、prepared assembly 和打包布局实验不再提供构建或运行入口；历史证据归档到结果目录，不是生产分支。

TileLang 构建生成普通和解析接触装配，以及共用的 PCG 求解器。保留现有数值公式、身份/列累加顺序、RF预算、错误锁存和同步边界；清理不重新选择求解方案或改变物理参数。

2026-10-15 用户授权将自写 CUDA 数值实现迁移为 TileLang。PCG 使用
TileLang 原生 warp shuffle、block/grid 同步及其 cooperative launch；保留
288-thread 分工、现有 BSR shared 缓存、局部行前缀、归约树和双缓冲工作区。
接口按 operator、vectors/workspace 归属声明，不传入未使用的索引和重复输出。
移除旧实现之前须通过独立 operator/RF oracle、故障/图/reset、多world、完整
2fold 和含装配的全帧性能对照；编译成功不构成性能验收。记录实际寄存器、
shared、local spill、驻留条件与分项时间，不以代码变短推断性能等价。

TileLang求解器以288线程、至少3 CTA/SM的编译驻留约束限制寄存器。
初始化按设备线程/shared上限与实际分区CTA数量选择缓存容量，shared预留
上界为2048+40×缓存块数；不足则逐次减半至零，不截断矩阵。该上界覆盖
固定归约/行前缀和16字节对齐，不能沿用旧CUDA内核较小的shared偏移。
拒绝超过编译驻留保证的分区；不加载旧CUDA求解库查询新内核资源。
运行时只有operator/workspace绑定和一次TileLang调用，不保留重复输出数组。

装配迁移保留当前发布边界和CTA分工：接触支撑reset/counts/emit/order及退役，
动态行分配/列/材料目标/转置引用，材料因子/有序块、共享接触tile、刚体块和
残差发布。采用组件拥有的张量记录、一次主机绑定；不传设备指针表或旧ctypes
描述符，不增加阶段、全局索引、浮点原子或贡献者重排。块内整数scan、buddy
分配和有序merge用TileLang表达；shared接触记录及mask在原CTA内复用。
以冻结装配库和独立矩阵为oracle，确认动态出生/消失/扩容、解析接触、空材料、
刚体、故障、图恢复与完整2fold。测试通过及全帧性能不退步后删除原生源码。

## Live topology publication (authorized 2026-10-12)

The existing local owner may assemble the current outer operator once and reuse its BSR coefficients for the unchanged RF/PCG budget. Material topology and data-dependent DOF tables are prepared on GPU for HPC; contact adjacency is emitted from current complete live physical contacts on device before numeric assembly. Future trajectory recordings are not symbolic input. Zero-force episode rows contribute no contact curvature in any subspace, without changing symbolic support or history. All lookup and storage-capacity failures are explicit failures, never ignored coefficients or truncated contacts. Static preparation, symbolic publication, numeric assembly and cooperative solve have ordered publication boundaries. Full LHS/RHS, dynamic births/deaths, body coupling and complete trajectory tests precede promotion.

## Direct contact block contributors (2026-10-13)

Current contact support is emitted directly from live slots into BSR adjacency
bits in the existing refresh publication. Ordered corner sources independently
serve diagonal/RHS/body/area consumers. No scalar CSR matrix or CSR-to-BSR
conversion is constructed. Existing transpose and material-destination phases
publish the same BSR references; there is no global block-contributor table.

Final contact-response producers directly publish the fixed80-byte assembly input
record for each current live slot: four IDs, four weights, three force components,
and six entries of K=alpha I+beta n n^T, with alignment padding. Without area
partitioning, response evaluation writes the record using its final local response.
With area partitioning, the existing area stage writes it using the scaled response;
the earlier response stage does not publish an unscaled assembly view. Preserve
FP32 rounding of the local response before forming K. Both soft and rigid BSR
assembly consume this same force/tangent record. Area-disabled fused publication
omits the duplicate five-channel response and six-channel normal-product stores;
area/native consumers retain their required scratch. Persistent slot geometry
and history retain their existing ownership.

The slot owner allocates this transient numeric view; BSR aliases it. Slot numbers
address records directly, without a new index table. There is no separate packing
traversal in column publication, no added kernel or synchronization boundary. Every
producer of a ready response must publish the matching assembly view; synthetic
fixtures that bypass response evaluation must seed the packed force/tangent before
any soft or rigid assembly. Snapshot/reset ownership
includes this buffer. No stale-data fallback or deferred repacking is permitted.
Analytic body point data remain in the canonical slot store.

Within the numeric CTA, the original corner-loading lane vector-loads one record
into its existing shared tile. Reuse the six K entries across soft/rigid Gram
expressions. Preserve each destination's nine private accumulators and original
identity-ordered sums. Shared integer masks route contributions to unique owners;
there is no runtime contact hash/dedup, floating atomic assembly or extra barrier.
Arbitrary corner/column spans use the existing bounded tiles. Body-body/joint,
diagonal, plane, RHS and preconditioner formulas remain unchanged. The input view
is transient numeric storage included in graph snapshots/reset, not an additional
history or a globally single-read/contact ownership claim.

### Compressed assembled BSR (authorized2026-10-13)

Rows retain stable reserved intervals with separate active ends under local-only-pcg.md. Existing column and reference integers
share one aligned int2 allocation; views alias it, without duplicate index storage.
A reference directly encodes coefficient offset, symmetric-six-entry format and
transpose. No per-block format/offset table or further indirect lookup is allowed.
Only contact-exclusive soft-soft blocks use six entries. Material and all rigid
blocks retain nine; global operator symmetry alone does not imply an internally
symmetric off-diagonal block. Numeric upper blocks are published once; lower-row
references point to the transposed upper block as before.

Assign fixed six-entry addresses at column publication. Existing unique material
pair tasks assign their full-record addresses before the transpose-reference
phase; this reorders existing stages and adds none. Full rigid addresses are fixed.
Material blocks initialize all nine scalars. Contributing contact-only and soft-to-body owners
start from exact zero locally, eliminating preliminary zero stores and rereads.
Zero-contribution rows use the fused cleanup specified at the end of this contract.
Body publication initializes remaining full rigid blocks. Address bounds must fit
the encoded integer range; missing symbolic support/overflow remains fatal.

The cooperative PCG vector-loads the compressed records and expands them only
in shared memory, retaining oriented coefficients across the existing RF/PCG actions.
Bound cache capacity at setup by partition extents and cooperative residency;
reduce the cache reservation if necessary, down to zero. Uncached entries use the
same direct reference decoder; never truncate the operator. Reuse the existing
single scalar input for cache capacity. There is no expanded global matrix,
additional global index array, contact-factor action or extra solver barrier.
All RF equations, output order, fixed-row masking and diagnostics remain unchanged.

Dynamic row storage preserves coefficient formats and accumulation order. Block-cache publication derives a compact local prefix from effective row lengths and gathers direct global row addresses; reserved holes are never solver work.

## 膜几何精度

膜面积比使用形变梯度两列叉积的范数，避免Gram行列式两个近数相减。叉积分量的差积采用局部FP32补偿：显式round-to-nearest乘积与FMA恢复乘积舍入误差，禁止不对称收缩把精确相等的两个乘积变成虚假非零值；其他算子保留原FMA策略。面积梯度使用同一叉积归一化后的法向与形变梯度列再次叉积；force、局部块和PCG action共用该几何结果，不在force中重新求Gram差。保持原面积下限、材料能量、正曲率近似、FP32、局部生命周期和所有求解分支；不新增回溯、正则项或全局暂存。验证一般形变与近共线输入的面积/梯度对FP64参考、能量有限差分、局部块与完整action一致性及W1/W8性能。精确旋转共线输入必须得到零叉积、原面积下限和零面积梯度。

## GPU 初始化（2026-10-15）

材料和几何表、代表映射、静态邻接、贡献者和初始支撑的派生计算在设备完成，直接生成既有装配 ABI。主机只使用形状／资源和显式初始化容量元数据，不下载材料表重建装配数据。编号、每个目的地的贡献累加顺序、数值舍入和容量失败语义保持不变；排序／扫描依赖在准备接口内发布，不能加入 outer 链。

GPU 准备按原始 uint32 位字典序去重，代表为原始最小元素号；几何归一化、尺度和表重建保留 FP32 舍入。材料元素先按种类、再按原始元素号排列；顶点 incidence 和每对材料块的贡献者保持原遍历次序。空行、非法材料 proxy、非有限输入和容量错误必须显式处理。准备接口可读取固定长度容量／错误元数据以精确分配原生 ABI，禁止下载物理或索引表参与 CPU 计算。初始化后仍为原 BSR、PCG/RF 和 DAT 单一路径。

## 刚体装配局部复用（2026-10-15）

刚体自身不进入交叉块peer标记。既有CTA内每warp协作遍历一个顶点的有效接触行，不由单线程串行加载整行。上三角刚体间接触块在原刚体CTA内读取有序角点，每个接触的合并权重、力臂及K放入有界shared tile供36个矩阵分量共用；保持顶点、角点、矩阵乘积的原累加顺序，关节贡献仍先于接触。只增加必要的block内生产/消费同步，不增加kernel、全局暂存/索引、浮点原子或求解阶段。惯性、自身块、关节、RHS和预条件公式不变。空mesh区间必须满足contact-storage发布不变量。

## 统一分区与刚体稀疏支撑（2026-10-16）

按用户的G1性能与block分配要求，初始刚体支撑只含自身和直接关节两端；既有reset恢复该静态支撑，emit加入当前完整接触产生的刚体/软体列。不得按力阈值删除当前接触，保留原容量上界、固定系数地址、列顺序和全部数值公式。邻接构造复用设备关节incidence，不在CPU生成支撑。

初始化使用同一套资源规则：block数同时满足288自由度/块上限和静态结构块数相对shared缓存预算的工作量要求；预算复用编译驻留保证下的二分缓存容量。按工作量扩展最多一波SM，行数约束可要求更多block，总数仍受合作驻留上限限制，不能仅因存在空闲SM而增加block。静态结构由材料块数、刚体自身和关节数的尺寸上界估计，不读取CPU数值表。初始按完整3维软体/6维刚体单元连续等分；某块超过288自由度则增加block重新划分。后续设备分区遵循下一节。缓存按最多96个3维行、合法支撑上界和驻留预算预留，覆盖合法边界变化；超出缓存的有效块仍完整参与action。没有“小系统/大系统”模式选择。

单block的标量归约直接写shared结果，由block barrier发布，不写跨block临时区、不执行grid barrier；多block保留原归约树和发布边界。单block内部加法顺序不变。分区变化导致的FP32差异必须报告；预算、RF、失败诊断不变。grid大小只在初始化确定；行边界可在GPU更新，graph回放不增加CPU参与或新阶段。

### 当前支撑的GPU工作均衡（2026-10-16）

用户授权用当前有效行长度更新连续分区。捕获grid固定，保留上节静态资源分配，不按潜在全连接容量强制增加block；不存在动态launch或单/多block模式切换。不跳过合作grid barrier。本节只规定已分配block之间的工作均衡，不声称单block能在图回放中扩展为多block。

在既有支撑prefix阶段比较新旧有效行长度，只有长度变化或首次发布才评估分区。工作量为每个3维行的非零块数加一（包含固定行处理），同一刚体两行作为不可分割单元。块内scan发布一个每单元整数工作前缀，用于选择连续等工作量边界；候选同时满足每块不超过288自由度及剩余分区容量，覆盖每个单元恰好一次。旧分区仍满足约束；先并行计算旧最大工作量，若全局平均工作量这一理论下界已不满足八分之一改善，则不执行边界搜索。只有候选最大工作量较旧分区至少下降八分之一才覆写边界，避免小波动频繁改变归约顺序。此阈值是调度成本控制，不是数值收敛条件。不读系数或按力阈值删边。

复用既有发布kernel和随后的kernel边界，不新增全局同步阶段、原子计数器或主机回读。工作前缀和可变边界纳入snapshot/reset；新增4字节/单元加一个末端整数的工作存储和block内扫描同步须报告。单block无需计算长度变化归约或分区前缀。PCG的数学算子、列内累加、RF预算和诊断不变；跨block归约顺序可能改变，必须验算并做完整抓取回归。

数值接触装配仅消费 contact-storage 发布的非零力、非零权重软体角点区间，
保持原身份顺序。整行无贡献时，直接跳过全部接触块遍历、矩阵读写及shared
装载，只保留原线程位置的行尾材料力、plane、惯性、RHS和对角逆计算，以保持
原浮点运算。历史邻接、符号BSR支撑及活动行布局保持不变。

这些空行拥有的旧接触专属六项块和软体到刚体九项块，在已有引用发布阶段
按当前有效上三角列并行归零。材料九项块由材料任务完整覆写，不额外清零；
刚体所有权的块保持原装配。引用更新和清理共用同一次元数据遍历，无新增
阶段、逐接触标记或清理索引。承载行仍在原shared tile内从零构造接触专属块。
精确零判断不使用阈值；重新受力后直接恢复完整装配。

### ABD资源复用（2026-10-28用户授权）

初始完整单元分区须为尾部剩余标量行预留容量：每个边界不早于
总行数减去后续CTA总容量；容量288可整除3/6/12，因此该下界仍是完整单元边界。
使用原均匀单元目标与容量下界的较大值，避免只因尾部刚体较宽而新增CTA。
在线工作均衡、缓存布局、驻留限制和缓存容量规则不变；跨block求和顺序变化
必须经完整抓取回归验收，不以冻结矩阵测试替代。

预条件作用按软体3维与当前完整刚体维数使用常量索引，保留原乘加顺序，
不把所有软体行按12维动态索引访问；复用同一PCG内核和工作区。

局部接触装配利用J=(wI,X0I,X1I,X2I)及对称K消除重复累加器；
只在原发布边界展开成原12维完整上三角，保留全部交叉项与贡献顺序。
无需新增全局编码、索引、缓冲或kernel。块内缩减结果经shared交换以便并行
写入原布局；编译驻留约束不得用local spill换取表面寄存器降低，须实测验证。

装配仅发布BSR消费者实际读取的逆矩阵、RHS及错误诊断。6D局部归约不另算旧方向向量与预条件点积，PCG的方向/点积由驻留求解器内部唯一负责；删除其无人读取的全局数组和RFImage/RFSeed旧声明。对外位移、残差、RF历史和错误语义不变。

### 可选布料低频修正

通过求解设置选择布的普通 Hessian 或 PD 装配、以及低频模态数。默认使用普通装配，模态数零跳过修正。PD 膜使用奇异值近端，弯曲使用静止网格余切权重。布料模式和材料选择相互独立。初始化时在 CPU 上按静止 PD 膜梯度和弯曲余切权重装配标量刚度 K，去除固定自由度后在 GPU 上求 Kφ = λMφ 的最低模态。M 为自由点集中质量除以其均值，固定点模态值为零。静止基不含阻尼和接触。每个 outer 由当前完整装配算子求 Galerkin 初值，原 PCG 在剩余右端继续，向下游发布完整步长、原右端与一致残差。静止基在准备阶段按网格、静止几何、边界、质量和材料缓存，由各世界复用，动态接触、阻尼和材料项参与当轮粗矩阵。粗矩阵分解失败进入求解诊断。该功能面向布壳，可与刚体接触共同使用。

`SolverSettings(coarse_modes=k, pd_cloth=False)` 将每个标量布模态沿三个坐标方向展开，粗系统维度为 `3*k`。`pd_cloth=True` 同时切换膜和弯曲材料。固定点和非布点的粗位移为零，刚体仍参与余量求解。启用 PD 时，具有面内弹性的膜要求正剪切系数。两项选项独立，适用于非 MPM 的三角布壳及其耦合刚体。

初始化在设备端去重三角形边，在自由布点上组装图拉普拉斯的主子矩阵，使用 cuSOLVER 求最小的 k 个特征对。当前求谱临时矩阵的元素数是自由布点数的平方。只保留标量基。网格拓扑与固定标志相同且已有足够多模态时，同一个仿真内的材料切换、同模型多世界与 reset 复用该基。每轮用 cuBLAS 和 cuSOLVER 形成并分解完整粗矩阵。CuTe 原生 AOT、稠密库调用和 PCG 一同进入 CUDA Graph。

### Prescribed cloth vertices

The unknown is a correction to the current trial. Prescribed vertex corrections
are zero. Evaluate material and contact terms at the prescribed motion, retaining
their contributions to free vertices. Before PCG, publish the projected system
`P A P, P b`, where P masks prescribed coordinates. Both orientations of an
off-diagonal BSR block share storage. Keep the sparsity pattern for reuse and
clear the numeric block once. Apply the same mask to forwarded directions and
Galerkin corrections. Reassemble released vertices on the next solve.
Check live pinning and release with `python -m pytest tests/test_pcg.py::test_pinned_pcg`.

### Optional friction predictor and cloth correction

With PDAS enabled, cache the recovered force before Coulomb projection.
For a matching deformable contact, express its tangential part in the current
frame. If the norm of that force minus tangential displacement divided by
mean tangential compliance exceeds the current Coulomb radius, set the radial
slack to zero for this linearization. Retain the normal law and final disk
projection. Reset validity at step start and invalidate mesh slots before
recovery. The optional Galerkin solve remains independent and runs every
outer iteration. Defaults disable both options.
