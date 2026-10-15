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

The existing local owner may assemble the current outer operator once and reuse its BSR coefficients for the unchanged RF/PCG budget. Material topology and data-dependent DOF tables are prepared on GPU for HPC; contact adjacency is emitted from current complete live physical contacts on device before numeric assembly. Future trajectory recordings are not symbolic input. Current zero-force episode rows remain operator contributors. All lookup and storage-capacity failures are explicit failures, never ignored coefficients or truncated contacts. Static preparation, symbolic publication, numeric assembly and cooperative solve have ordered publication boundaries. Full LHS/RHS, dynamic births/deaths, body coupling and complete trajectory tests precede promotion.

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
Material blocks initialize all nine scalars. Contact-only and soft-to-body owners
start from exact zero locally, eliminating preliminary zero stores and rereads.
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
