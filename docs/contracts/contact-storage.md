# Baseline contact storage

Plane 使用直接顶点状态；self contact 使用稳定 slots。当前法向、权重、physical prior、lambda/k 和身份由各 slot 唯一拥有。持续接触原位刷新；退役完成后才分配出生 slot。每轮完整刷新 AL 与 DAT 各自的集合，不用 AL 子集代替 DAT。

身份匹配按原完整身份和法向判据转移历史。子步首轮执行原缩放，其他轮不重复缩放；预测不推进持久历史。CSR 指向 slot/corner，容量不足使步骤失败，不丢弃接触。

原打包预测候选/临时接触数组仍是预测流程工作区，不是可选的旧求解路径。对外通过 `World.contact_snapshot()` 导出当前 slot/plane 状态。

图捕获保存恢复持久存储；reset/拓扑替换重建绑定并冷启动该输入的历史。详细发布顺序见 [nonlocal 流水线](nonlocal-pipeline.md)。

确定性要求：相同物理输入、同一GPU与编译环境下，重复执行的物理位置、速度与按完整身份对应的接触历史必须逐位一致。临时队列/slot编号可以不同，但不能改变物理计算结果。CSR发布完成后，每个顶点的接触邻接按完整(kind,left,right,corner)身份字典序排列，所有local及matrix action以该身份顺序确定分工和归约次序；刚体并行条带及固定归约树由多刚体合同定义。排序不得修改接触集合、几何、历史转移、力律、容量或预算；不得按非确定slot编号排序代替身份排序。保持发布边界，无跨block未同步读写。

诊断导出也按完整接触身份排列全部关联字段，使接触力统计不再随临时slot顺序改变；导出不写回仿真状态，不属于GPU步进路径。

接触集合不变时复用已知邻接顺序；发生出生/退役时，持续接触按保存的旧邻接位置恢复顺序，退役项删除，仅对新增邻接按完整身份排序并与持续项合并。slot出生清除旧邻接位置，包含同轮退役后复用；CSR区间变化不改变逻辑顺序。旧位置读取与新CSR写入通过独立整数工作区及现有发布边界隔离。新增整数状态纳入原slot存储、图捕获恢复和reset生命周期。每轮几何/历史刷新及邻接累积系数清零照常执行，不以接触数量相同推断集合相同。

预测允许临时复用打包CSR。上次slot邻接区间必须保存在独立整数状态中，不能从预测改写后的CSR读取；每次slot发布从持久邻接位置恢复输出，包括集合未变化时。区间快照读取与更新分属现有kernel边界，禁止相邻顶点读写旧区间发生竞态。

2026-10-03授权高degree排序优化：小几何布局（每实例最多1024点）以单顶点协作块对新增邻接做并行归并排序，使用现有两半整数工作区；排序阶段O(b log² b)比较工作，固定block同步后交换两半。持续项通过单独的恢复kernel先全部保存在原CSR；kernel边界保证所有旧区间读取完成后，才允许协作排序复用第一半工作区。排序完成后复用第一半存持续项，最后并行二分归并发布，避免覆盖未读输入。大网格保持原已验证调度，避免低degree任务过度拆块。持续项恢复新增一个全局kernel边界，合并、排名及发布语义不变。排序结果须与原身份字典序完全相同，不改变浮点接触求和顺序。

2026-10-03授权接触响应吞吐优化：小几何布局(n<=1024)按接触行安排足够的固定任务块及满线程行映射，最多每批约128块并按world分摊，容量限制块数；大型布局保留原调度。slot birth/retire/finish的行遍历同样使用该并行规模，保持原模式间kernel边界；slot响应仍在原冻结状态计算一次且覆盖全部live行，禁止按零响应跳过，不改变颜色/力/历史。

prefix/哈希清理/CSR发布保留原边界；哈希表容量不变，维护工作随实际占用项变化。每次表重建的插入阶段，只有首次将空位置变为非空的线程把该位置追加到占用列表，每个非空位置恰好记录一次。下一次集合变化时，prefix阶段按此列表清空旧表；后续scan边界重置列表计数；scatter按原确定性插入规则重建。集合不变时保留表和列表。空集合、退役后同轮复用以及reset均遵循此生命周期；列表与计数纳入slot存储和图捕获恢复。不得在其他block仍读取旧列表长度时清零计数，不引入额外kernel。IncPrevious仍按完整live CSR范围置零，排序工作区按原区间维护。

持续邻接的stage_survivors使用每顶点协作块与固定前缀和压缩，保持旧身份序列，整个stage的kernel边界后才允许排序复用work；不按slot分配次序归约浮点量。

小型混合PCG local完成软/刚体RHS装配后，ContactResponse前三个临时通道可由local复用为当前方向的接触action。物理力/AL状态仍由slot state/data拥有；下一次response装配覆盖前三通道后才允许再次初始化。系数通道3/4保持冻结。详见local-only-pcg中的生命周期，不为该复用新增存储。

2026-10-03用户授权：带显式body的双状态路径在物理slot匹配之前抑制同批等价响应，不改DAT候选。将非零权重支持按顶点ID排序，比较支持、接触距离、每角点weight*normal及切向权重；法向/摩擦不同的接触不得合并。数值判据采用MotoSim的64*FP32 epsilon相对容差与1e-6标量底限，支持零判据为256*epsilon/(1-256*epsilon)。增加权重检查保护原AVBD切向响应，当前同模型radius和摩擦参数一致。plane不参与。

每个等价响应保留(kind,left,right)字典序最小的当前primitive。比较基于完整同批输入，只受更早且等价的primitive抑制，不能以不确定原子队列顺序决定代表。选中的primitive才执行原slot匹配、历史转移和新生；被抑制primitive沿原退役流程释放，不将其lambda/k累加或迁移给代表。代表改变时遵守原primitive历史策略。

物理响应入桶前，对最近点求值已返回精确零角点权重的VV/VE特征，按全局顶点ID统一端点方向，从该公共特征重新计算权重、距离与法向；不再由各自不同的完整VT/EE几何路径产生不同舍入。只有精确零参与此降维判定，不扩大已有支持容差、不将近边内部接触改为VE。输出映回原primitive角点和法向方向，因此slot身份、切向约定和历史策略不变。完整VT/EE响应仍沿原几何求值。此规范化仅在物理响应分组路径执行，DAT的候选、几何与截断不受影响。借鉴IPC Toolkit的最近特征分类与统一距离求值，不采用其重复barrier权重累加或势能。

物理geometry阶段保存同批原始响应并建立按非零支持顶点集合hash分桶的整数链表（桶数为几何顶点数，hash碰撞仍逐项比较），完成所有geometry后再选择和发布。生产每条响应时计算其支持顶点的稳定排序置换及顺序相关的整数混合hash；相同支持必然同hash，不按浮点距离/法向分桶。置换编码复用physical geometry第10个暂存通道，后续比较直接按置换读取原权重，避免在每次链式比较中重做排序；原始权重/法向及输出角点顺序不变。比较只扫描同组，精确比较和字典序代表规则不变，不能以等价关系传递性假设省略必要比较；不全表两两比较、不全局排序。距离/权重/法向及support hash复用原physical geometry暂存；整数分组暂存纳入batch capture/reset。head清理融合原slot clear，原geometry直接累计raw计数，VT/EE物理geometry合为一个生产kernel，选择与slot发布融合为一个消费kernel，不增加每outer的launch数，保留retire/birth/CSR边界。普通无body VBD路径保持既有语义；不引入trial回溯或改变dual更新。

2026-10-04用户授权接触episode持久化：原物理距离阈值只控制新生，不立即退役已有接触。每轮先从上轮live slot重新计算anchor最近点/法向/权重；仍在检测距离内则续期，否则在episode保留期内继续发布并参与原接触装配、AL和CSR。当前搜索只追加未在旧live表中的primitive，避免同身份双重发布。到期但再次在检测距离内的旧身份直接续期，保持原历史转移规则。几何退化到零距离时沿用上一有效法向/权重，避免空法向；不更改DAT集合。

episode权重初值1；每次原AL endpoint更新后，若trial的冻结接触gap不超过64*FP32 epsilon*length_scale，或更新后的法向力为正，则恢复1；否则乘0.9。下一次刷新时，未重新检出且权重低于0.01才退役，即连续44轮张开且无力后退役。跨物理步不清零episode，只有reset/拓扑替换冷启动。阈值决定寿命，episode同时参与下述响应与矩阵加权。AVBD first-outer warmstart仍仅执行一次。

带body的等价响应去重对旧保留记录和新候选的并集进行，仍取完整身份字典序最小代表；被等价代表替代的slot立即退役，不因episode保留重复响应，不迁移/累加它的lambda。存续slot每轮从anchor重新线性化，不复用陈旧几何。episode纳入原存储capture/reset；新增发布边界只遍历previous live列表，不扫描全容量，不修改搜索缓存或增加全局排序。容量不足仍明确失败。

2026-10-04用户纠正后补齐持久slot求解权重：episode权重同时用于物理响应和求解矩阵，不只作为退役时钟。每个live mesh slot在冻结epoch内以episode乘原AVBD投影力（包含切向响应），法向曲率始终为episode*k；零力时法向曲率不清零，切向曲率仍只在有法向响应时存在。对应现有alpha*I+beta*n*nᵀ存储：受力且mu>0时alpha=episode*k，beta仅为原接触阻尼；否则alpha=0，beta=episode*k加上受力时的原接触阻尼，各阻尼也乘episode。零力时force严格为0，不加入将间隙拉回零的弹簧力。

此法向矩阵/响应参考MotoSim默认global-only ScalarPdal消元后的法向块，不宣称移植它的完整摩擦/AL formulation；当前lambda/k仍由既有AVBD endpoint投影和beta更新，存储未乘episode的历史，避免下一轮重复缩放。episode续期/衰减仍在既有finish内发生并于下一次response冻结消费。所有mesh消费者（原生VBD、soft/body PCG diagonal/action/RF）使用同一response通道，无额外pass或矩阵存储。解析plane由独立直接顶点接触组件拥有，本次slot接入不改变其力律或制造永不退役的远距plane曲率。

## Scene-sized capacity and collision membership

Contact capacity 0 selects an allocation plan at scene preparation; positive
values remain explicit user limits. The plan counts three DOFs per collision-
eligible soft vertex and six per body, with body surface sampling providing a
lower bound on geometric workload. Slot/candidate capacity is the next power of
two above max(1024, 8 times this count); default search-cache capacity is the next
power of two above max(32768, 32 times this count). These are allocation estimates,
not collision completeness bounds. Overflow still invalidates the step; never
truncate candidates, silently change physics, or resize inside a captured step.

Volume interior membership is derived from tetrahedral support minus explicit
surface triangles/edge endpoints. Interior vertices stay in material/inertia and
linear solves, but do not enter VT query tasks or analytic-plane constraints.
Existing explicit collision masks are intersected with this topology mask;
standalone particles and shell vertices remain eligible. Reordering remaps the
mask and packed query IDs. Runtime scene counts never select new executables.

## Same-outer geometry reuse in force-only publication

When retained DAT separately owns candidate generation and acceptance, the
subsequent force-only candidate scan first looks up the complete primitive
identity in the previous-live slot table. Persistent geometry has already
refreshed each such identity at this same anchor; a table hit needs no second
coordinate gather, closest-feature evaluation, or response publication. This
also covers old identities that persistent refresh decides to retire: the
existing no-rebirth-until-retirement behavior is preserved. No geometry is
reused across changed anchors.

Force-only scans do not emit the native VBD DAT candidate scratch or its count;
retained DAT candidates and capacity remain independently owned and checked.
Physical response capacity checks remain in force. Native VBD scans that also
produce DAT reference geometry retain their original candidate generation and
checks. New identities, response deduplication, AL history, and CSR ordering
keep their existing rules.

## Complete CSR reuse with independent retained DAT

Dual-state PCG's retained DAT owns a separate candidate buffer and does not
modify the physical CSR. Its refresh publisher therefore retains physical CSR
indices/offsets, identity ranks, and the slot hash when the existing slot
membership-change flag is zero. Birth/retirement, including same-count
replacement, follows the full prefix/scatter/order publication. The first slot
epoch must publish a valid CSR even when it is empty: packed capacity offsets
are allocation placeholders, not an initialized adjacency cache. Reset restores
this cold-epoch requirement. No decision uses contact count equality. Native VBD still restores
CSR because its prediction may overwrite it.

Even in a clean epoch, update public force/plane counts and capacity status,
refresh physical geometry/response, and clear the full live ContactPrevious
accumulator. Its extent comes from the preserved CSR. Do not consume fresh
unsummed degrees as offsets. Dirty epochs retain all existing kernel boundaries
and deterministic identity order. Runtime scene sizes do not compile kernels.
