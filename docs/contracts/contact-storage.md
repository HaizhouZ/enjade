# Contact identity, history and publication

Plane 使用直接顶点状态；mesh/analytic contact 使用统一最近特征身份和稳定存储 slot。身份决定唯一性和历史，slot 只表示存储位置。每轮完整刷新 AL 与 DAT 各自的集合，不能用 AL 子集代替 DAT。PCG、接触力律、RF、DAT 覆盖与迭代预算保持各自组件的定义。

## 有序流程与所有权

主机侧由 `ContactSlots` 统一拥有 slot 张量、历史刷新、几何生产和响应发布的绑定。DAT 借用同一所有者，不建立镜像对象或第二套响应入口；BSR 所有者直接提供退役及支撑刷新操作。该组织方式不改变以下设备阶段和同步边界。

1. 从上轮 live contact 的几何支撑重新计算当前最近特征；搜索生产者从当前候选产生同一命名空间的身份及规范几何。
2. 在唯一的当前身份索引中合并相同身份，选定持续历史来源。每个身份仅发布一份几何；重复生产者不能形成候选链表。
3. 在既有生产/发布边界之后，持续接触读取一次历史、更新同一 slot 并发布冻结响应；新接触只登记出生请求。
4. 未被选用的旧 slot 退役并使旧邻接失效，再分配出生 slot、初始化历史及发布响应。
5. 既有邻接边界完成支撑发布、排序和面积处理。endpoint AL 更新同一 slot 历史；下一轮继续使用上述身份规则。

没有浮点响应匹配、旧 primitive 身份查找、第二套历史索引、独立历史搬运或重新打包阶段。几何支撑是下一次最近点求值的输入，不参与另一套身份查找。详细 nonlocal 顺序见 [nonlocal 流水线](dual-state-local-pcg.md)。

## 身份与持续接触

身份为两个非负32位特征编号；顶点、边、三角面、解析形状占不相交静态编号区间。对称两侧按特征编号规范排序；shape-mesh 保持 shape 在前。完整64位值才是身份，hash 只用于寻址，不能代替精确相等。静态三角边编号由模型准备阶段建立并验证容量。

只允许精确零权重降低特征维度。规范角点和几何运算必须由该身份决定，使不同 VT/EE 或 shape-mesh 生产者得到逐位一致的几何；不能用首次到达者决定物理结果。生成阶段重用最近特征计算的中间量，仅构造一次最终距离、法向及解析见证点。发布阶段不重新计算最近点。

持续接触保存其完整几何支撑，避免只对降维后的点/边重算而错过向原三角面迁移。刷新后身份不变时原位保留 slot 与支撑；身份改变时由该持续支撑转移已有历史。多个旧接触归并到同一新身份时，旧身份已经等于新身份者优先，否则按完整支撑、旧身份的字典序选定唯一历史。历史不相加。此规则属于接触寿命定义，不能以旧 primitive 查找补救。

全新身份没有持续来源才冷启动。新身份的支撑由全部新生产者的完整支撑字典序确定。角点方向变化时同时变换旧乘子和旧法向；其后执行既有法向对齐大于0.5、切向投影和 Coulomb 截断规则。首次 outer 仅执行一次历史运输；预测不推进持久历史。生产更新的 `force_decay=False` 在有效承载时保留运输后的法向、切向物理力，不执行原帧初力衰减；`True` 保留旧行为作自动对照。两者都保留原切向罚刚度历史更新及零力 episode/退役行为，不通过修改 alpha/gamma 间接改变 prior depth 或接触寿命。默认采用FB及force_decay=False；AL和force_decay=True仅由显式配置选择。共同接口见 [法向互补组件](contact-complementarity.md)。

搜索margin只定义新候选覆盖。新接触在当前DAT接受的anchor最近几何距离不超过contact radius加各角点绝对权重乘物理半厚度之和时激活。每个timestep首次outer按同一半径重判上一帧接触，不因历史正力或episode跨帧保活。当前步内已激活的有效接触，在后续outer退出半径或搜索margin后仍重算几何并参与求解，直至本步结束；不附加退出容差。保持求解行不固定历史力，不修改gap零点，卸载由当前互补响应及恢复决定。新候选不能借此提前出生。退役身份及合并规则不变，DAT搜索和覆盖独立。新接触的 episode 初始化为1；既有接触只在端点法向投影力非零时将 episode 重置为1，零力时按原衰减系数更新，重新检出本身不重置。每轮从 anchor 重算支撑。几何退化到零距离时仅可沿用该身份已有的有效法向/权重，新奇异接触遵守原距离/status 排除规则，不能借用其他身份的历史。

## 唯一索引与存储

每个当前身份在开放寻址表中只有一个条目：完整身份、唯一持续历史来源。首次成功插入者追加一个占用位置并写出规范几何；重复生产者只参与必要的来源/支撑选择，不存原始候选链。生产者不读取尚未完成的几何，既有 kernel 边界保证发布可见性；无锁等待、跨 block 自旋同步或新增全局边界。

表在分配时初始化为空。持续项在唯一发布后、新生项在出生发布后，各自复位最后使用的 key、owner 和 carrier 哨兵；发布期间没有生产者再探测此表，唯一条目之间互不读取。几何 payload 留在原位，下一轮直接覆写。出生发布同时归零已消费的占用计数（其工作循环只读取独立出生计数），下一轮 clear 只重置既有顶点工作区和其他计数，不再遍历占用表，block 数也限制到覆盖顶点所需数量；既有 kernel 边界保证复位完成后才开始下一轮。无 cooperative kernel、跨 block 同步、新增轮次索引或暂存缓冲。有限次数探测耗尽或接触/索引容量溢出都使步骤失败，不得截断或静默继续。

同一 slot 的32字节历史记录唯一拥有 lambda3、k1、normal3、episode1。刷新和 endpoint 直接读取/写回，采用对齐16字节访问；不保留 AoS/SoA 镜像。当前几何缓存及 BSR 冻结输入是消费者所需视图，不是第二份可写历史。持续支撑未变时不重复写回。出生先初始化全部历史再计算响应。出生分配从已知source位置直接读取唯一身份，删除pending key中转；其索引条目仍在出生发布结束后复位。

新 minmap/FB 在同一 slot 另存一个法向求解乘子，语义和更新由[法向互补组件](contact-complementarity.md)拥有。它不是上述物理力记录的镜像；身份失效、新生、运输及图状态保存恢复必须同时覆盖它。对外物理力仍取原记录，不以该求解乘子替代。

普通当前几何为12个 float 的对齐记录，解析几何为24个 float：权重4、法向3、距离1、完整64位新生支撑引用及解析见证点/填充。索引保存唯一当前身份，几何记录不再镜像它。占用位置列表仅供唯一发布遍历，不是另一套身份映射。

reset/拓扑替换冷启动该输入的历史并重建绑定；图捕获保存恢复全部持久及必要暂存状态，包括索引、占用位置、分配器和邻接。对外 `World.contact_snapshot()` 按统一身份导出，不写回仿真。

## Episode 与响应

本节原AL力/曲率门控只适用于`normal_form=al`。新minmap/FB的有符号仿射截距、零力非零曲率及最终投影由[共同法向组件](contact-complementarity.md)定义；episode寿命仍共用本节规则。

episode 初值1。每次原 AL endpoint 更新后，只有更新后的法向力为正才恢复1，否则乘0.9；检测距离内重新检出不重置。下一timestep首次刷新按激活半径重判；步内已激活行持续，episode 不负责激活或跨步保活。跨步不清零；reset/拓扑替换才冷启动。

每个 live slot 的 episode 同时乘原 AVBD 投影力及求解曲率。受力时 alpha=episode*k*a，其中 a 为摩擦饱和比例；beta=episode*(k-k*a+阻尼)。无摩擦时 a=0。投影力为零时，软体和刚体均不保留曲率；承载接触保持完整耦合。此规则不删除接触或历史，lambda/k 历史不乘 episode，避免重复缩放。plane 仍由独立组件拥有。

此响应参考 MotoSim ScalarPdal 消元的法向块；不声称移植完整摩擦或 AL formulation。法向、摩擦、AL 更新及 episode 常数不由身份简化修改。

## 直接发布与支撑顺序

持续及出生发布从已加载的角点、权重、法向、physical prior、旋转后历史和解析点直接计算冻结响应，并写现有 BSR 输入；不能融合后再从全局内存重读同一数据。trial 坐标/body pose 明确只读；几何与历史传输仍使用 accepted anchor 与 physical prior。

上述融合顺序保留为旧AL对照。新原生minmap/FB必须依赖本轮bulk对角及面积，按[互补组件接口](contact-complementarity.md)分离几何/历史发布和最终响应发布：几何及支撑→本轮面积→trial材料/bulk→响应→数值装配。新阶段只读取已经确定的几何，不重新进行最近特征求值或历史运输；数值承载槽只由最终响应登记一次。

area-disabled BSR 的 packed 输入是 soft/rigid assembly 唯一冻结力和切线视图，既有80字节格式由 BSR 组件定义，不另写五通道响应副本或六通道法向外积。area-enabled 路径先保留未缩放响应，既有 area 边界发布最终加权输入。只有所有出生和持续项完成后才允许宣告响应就绪。单颜色消费者处理所有live接触，生成与独立响应重算均不访问颜色mask。

BSR 接触支撑直接由当前 live contact 发布，不经标量矩阵 CSR 转换。现有角点邻接是 RHS、body、area 消费者必需的 offsets/indices，不是 BSR 矩阵构造输入。每个有效角点均保留，包括有效零权重/零力角点；降维无效角点明确为-1/0。

所有邻接按统一(feature_a,feature_b,corner)字典序排列，不按 slot/原子到达顺序。相同物理输入、GPU与编译环境下，重复运行的位置、速度和按身份对应的历史必须逐位一致。统一身份替代旧近似匹配可改变旧版接触集合和求和顺序，不宣称所有旧轨迹逐位不变。

BSR角点邻接采用稳定行区间：起点保留在既有contact_offsets，实际终点由行元数据保存。每行的有效项连续并按统一ID排序；容量内只更新变化行，未变行不复制或重写rank。出生暂存在既有整数工作区，变化行在原order block内排序新角点、稳定压缩旧角点并合并到本行。退役/改键按旧rank失效，slot复用前完成失效。

现有reset按连续线程保存旧行区间，并按字直接覆写刚体静态支撑，不为每个顶点单独启动CTA；counts发布新长度并仅为容量不足行分配区间，emit写新增角点和刚体支撑，order写变化行和soft支撑。准备阶段从现有arena的一半空间为每行均分不超过预算的2次幂容量（不足8项则不预留）；空行保留其容量供后续原地复用，只有超过容量才增长。容量按2的幂取整，有界buddy空闲树由counts的一个warp独占维护，无跨block锁或新边界；回收已完成上一轮读取的旧区间。角点arena为8×cap整数，既有临时区仍服务排序，不保存第二份持久邻接。所有分配状态参与snapshot/reset。池容量/碎片导致分配失败时设置已有容量诊断、禁止后续消费；不得截断、全局重建或静默回退。有限容量与取整占用必须明确计入验证。

soft/rigid BSR 使用同一身份/历史发布者。预测只维护 DAT 覆盖和 membership，不生成第二份物理历史。BSR 支撑索引按消费者所需维护。

### 软体数值工作筛选

下述“只按非零力筛选”是旧AL对照规则。新minmap/FB登记非零力**或非零曲率**的数值槽，避免漏掉零截距的矩阵贡献；其余拓扑、清零与排序流程相同。

历史邻接与数值贡献独立。最终响应发布时复用已有力与权重，只发布当前非零力
且至少有一个非零权重软体角点的接触槽。面积加权在其原有最终
发布边界登记，不能按未加权响应替代最终响应。既有装配索引阶段只遍历已登记的
承载接触，在历史维护已分配的每顶点临时区间内紧凑写出角点并计数，不再执行
前缀和或另建区间起点。复用寿命已经结束的出生与排序工作区，以已有历史邻接
位置恢复统一ID顺序，不再读取身份键比较。无逐历史接触标记或新增kernel，不扫描零力接触。

数值装配只读取紧凑角点区间；零贡献不读取索引、力/几何/刚度，也不参与
接触Gram计算。非零项保持原浮点求和次序。清零旧
矩阵数值是独立职责：上一轮承载、本轮零力时仍须覆写旧接触系数，不能因跳过
数值贡献而留下旧刚度。刚体和软体均不保留零力曲率；历史寿命、BSR拓扑和DAT支撑保持不变。
所有新增设备工作区纳入capture/reset；零力重新激活无需重新出生或重建拓扑。
整行数值角点计数为零时直接跳过接触块遍历；保留原行尾数值完成位置，
避免移动对角求逆导致编译器改变浮点计算。
旧接触系数的清理由BSR已有引用发布阶段承担，具体所有权见pcg契约；
此判断不删除历史邻接或符号支撑，不额外读取零力接触payload。

局部BSR支撑：soft行在order已得到本行完整有序邻接后，按新增角点数或新旧长度变化判断重建；首次epoch也重建。未变行保留位图与degree；rigid广义行保留原reset/emit更新。变化行在同一block内用shared合并支撑；数值响应每轮刷新，不能把结构复用当作数值复用。


## Scene-sized capacity and collision membership

Contact capacity0 在场景准备时选择分配计划，正数保持显式上限。计划统计每个可碰撞 soft vertex 的3个 DOF、每个 body 的6个 DOF，body 表面采样给出几何工作量下界。slot/current-contact 容量取不小于 max(1024,8倍统计量)的2次幂；默认 search cache 为 max(32768,32倍统计量)的2次幂。此估计不是完整性证明，溢出仍失败，不在捕获步内调整。

四面体内部顶点由体支撑减去显式表面三角/边端点得到；继续参与材料、惯性和线性求解，但不进入 VT 查询或解析 plane。已有 collision mask 与拓扑 mask 相交；独立粒子/壳顶点仍可参与。重排必须同步 remap mask 与查询编号；运行时场景数量不能选择新可执行文件。

## 源码组织约束

接触实现采用共享的几何、身份、历史、搜索与缓存组件；同一数学运算不因消费者不同复制一份源码。重复参数组通过命名结构传递，结构仅存在于主机准备或编译展开阶段，不引入设备端指针追踪、数据搬运、额外同步或新 kernel。重构保留既有浮点运算次序、状态转换与存储布局；设备接口只声明实际消费者需要的参数，删除未使用输入及生产固定关闭的分支，并同步更新绑定和测试；编译期差异仍在既有内核内展开。用户要求接触源码总预算3000行，不能通过迁移接触专属逻辑到其他目录或压缩格式规避。

只有 BSR 消费接触历史和支撑索引；不保留颜色 mask、原生 CSR 或逐色接触装配。

### 空 mesh 发布

没有 mesh 接触对时保留已分配角点行起点，直接将实际终点覆写为同一起点；总有效项数为零。不得只清起点而留下旧终点，也不得遍历预留容量。沿用已有空发布kernel和图状态，不增加清理阶段。

2026-10-28 分配树修复：空闲节点保存最大可分配的二次幂块阶数；空池根为 log2(pool/unit)，已占用前缀不能计为空闲。初始化在GPU执行一次，必须与整数参考逐节点一致，包括部分占用和全满。TileLang表达式内联不能改变该不变量；本次仅将中间值显式存入局部标量，不增加迭代阶段或修改接触模型。回归：check_row_capacity.py及接触历史/支撑测试。

接触与DAT共享mesh几何准备（角点载入、相邻特征排除、现有距离前筛），但保留各自的规范特征、检测半径、预测与发布规则。共用接口在编译期展开，不新增GPU中间量、阶段或数据往返。查询与缓存布局由组件schema声明，原参数顺序和world视图保持一致。

## Friction saturation response

The production response always accounts for saturation of the Coulomb disk.
At the current outer, retain the same projected force and normal response.
Scale the tangential quadratic response by the ratio of the disk radius to the
unprojected tangent-force magnitude, capped at one; use zero when the radius is
zero. Freeze this response for assembly, line-search linear recovery and final
linear force recovery, followed by the existing physical projection. Mesh,
soft-plane and rigid-plane paths share this calculation. Episode and area scale
force and response together. There is no feature switch or additional parameter.
Normal AL law, damping, history, initial state and DAT remain unchanged.

## Collision thickness
Model mesh data stores one nonnegative collision half-thickness per vertex in
model length units. Shell vertices require strictly positive half-thickness;
`ShellMaterial.create_model` always uses half its full material thickness, with no
disable override. Low-level `Model.mesh(collision_thickness=...)` accepts an explicit
scalar or vertex array for shells. Creation, validation and loading reject missing
or zero shell thickness instead of silently using an infinitely thin shell.
Legacy shell files must be explicitly migrated from known physical material
thickness; membrane/bending coefficients are not sufficient to infer it.
Solid boundary and rigid geometry retain zero added shell thickness by default. Model composition, body append (zero added radius), serialization and
unit conversion preserve it. Runtime preparation packs it once. Search padding
is conservatively enlarged by twice the maximum radius, while each physical row
adds its barycentrically interpolated pair thickness to its activation radius.

## Contact continuity during complementarity iteration
Once activated within a timestep, retain the row and its physical history through subsequent outers, including anchor or trial separation beyond search margin. At the next timestep first outer, reassess physical-radius admission. Trial gap alone does not retire a row or reset its history. The selected complementarity law determines its force and response during the coupled solve; separated zero force is a converged condition, not a separate publication switch. New candidates still require physical-radius admission; there is no episode-based cross-timestep retention. DAT coverage is independent, and DAT acceptance does not rewrite recovered force.
