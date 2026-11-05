# Baseline simulation

2026-10-14 用户明确要求全面删除独立 FEM VBD。`Simulation` 默认直接构建 [BSR+PCG](local-only-pcg.md) 和 [双状态 DAT](dual-state-local-pcg.md)，不再创建 VBD 搜索、逐色 local/DAT/apply 或原生 CSR 后再替换。默认 inner=5、RF 开启；显式安装接口仍可在首次步进和捕获前重设预算。模型、dt、sweeps、substeps、外力、目标、材料编辑、reset、拓扑替换和 viser 仍为应用接口。当前 BSR 不支持 tet/凝聚 MPM，构造时明确拒绝，不回退到旧求解器。MPM 网格 VBD 已删除；当前 MPM Lite 通过直接网格 BSR 接入同一 PCG，见 [MPM Lite](mpm-lite.md)。

每个物理子步遵守现有双状态生命周期，接触力律、DAT、RF 和 GPU 阶段顺序不变。

错误容量和非有限状态使子步无效；捕获图不推进持久状态。拓扑替换重建绑定及图，材料修改重建相关计划。计时仅使用 Nsight，GPU 冒烟检查不构成性能或抓取保持验证。

## 长度单位接口

Model.length_unit 显式为 m 或 cm，质量和时间始终为 kg、s。旧存档没有单位时按 m 读取；Model.to_length_unit 返回物理等价的新模型，保留拓扑和质量。位置、速度、外力、驱动目标及显式 gravity/cache_slack 参数均使用模型的一致单位；默认 gravity 和 cache_slack 由模型单位确定。同一 Simulation 使用同一单位，拓扑替换不得改变其单位。在线状态不隐式切换单位。材料、接触及几何数值阈值按量纲换算，见 [单位数学](../math/units.md)。通用及软夹爪运行入口默认转成 cm，同时转换运动目标；存档保留原始 cm 轨迹，既有诊断和展示显式转换到 m/mm/N。

## 规定运动接口

set_targets 保存规定目标，state("drive") 不提前写位置或速度。双状态 PCG 的 trial 使用规定目标、anchor 经动态半径 DAT 提交。从实际提交位置进入下一子步；应分别记录目标和实际位置。初始化及 set_kinematics 是显式状态设置接口。

## HPC 设备推进（2026-10-15）

图准备完成后，CPU 仅提交运行命令；完整多步运行中的步计数、控制更新、物理推进、错误锁存及终止由 GPU 执行。该接口复用现有子步与 outer 工作流，不添加 outer 数值阶段；逐步同步／主机错误解释只保留为显式调试／结果读取接口。错误发生后设备停止继续推进并保留首个失败步，禁止静默重置错误后续跑。运行期间不得主机回读姿态、接触、收敛量或重新构建 plan。可选轨迹在设备保存，结束后显式导出；记录容量不足显式报错，不覆盖旧帧。准备阶段可创建图和分配固定容量；图准备本身不得改变持久状态。

嵌套设备循环的条件句柄必须在每次进入该循环前由原 reset kernel 初始化。CUDA graph 发射时的默认句柄复位不能代替每物理帧／子步复位；outer 的原停止条件和预算保持不变，不另加同步或 reset kernel。


设备接口：`Simulation.capture_run(controller=None, record=0)` 在首帧前绑定、预热并捕获。
`DeviceRun.launch(steps)` 只校验主机元数据、设置运行长度并异步发射一次图；帧序号在设备累计。
`result()` 是显式同步及状态导出边界，返回 completed、remaining、error、failed_frame。
状态位沿用现有 Count 错误位；64 表示轨迹容量不足，拒绝此次推进。错误锁存后再次发射不得继续推进。
默认不分配记录；`record=N` 在设备保存初始帧及最多 N 帧位置、姿态、关节状态和控制，接触摘要由 GPU 归约。
各 world 仍使用现有独立 PCG batch；支持串行／并发 batch、子步和嵌套 outer 条件循环。
reset、材料修改、拓扑／求解器重建或捕获预算改变使旧 run 失效；普通 step 不可绕过设备时钟。
跨流重复发射在 GPU 建立流依赖，不能并发覆写同一个 run 的时钟与状态。
GPU Tensor 禁止隐式 NumPy 转换，显式 `.numpy()`／`.cpu()` 仅用于输入输出／诊断边界。

## 模型初始化的设备边界

2026-10-15 用户要求：除 URDF 读取、基本模型加载和输入检查外，派生计算也由 GPU 执行。原始网格、物性、刚体与关节声明是上传边界；参考矩阵、面积、质量归集、拓扑与邻接、碰撞特征、接触分组、刚体旋转速率和初始关节坐标不得在 CPU 计算后上传。派生数组留在设备，直接供既有准备和求解接口使用，不为维持旧 NumPy 使用方式增加下载再上传。文件输出及调用者显式诊断是导出边界。主机可以依据输入形状或固定长度设备计数分配容量、绑定及提交；不得遍历设备结果生成数值表。保持数学、原始编号、稳定顺序及累加次序；初始化不增加 outer 阶段。

图捕获期间暂缓 Python 自动循环垃圾回收，结束捕获后恢复调用前设置，防止旧模型/solver 循环引用的设备存储在捕获中触发不允许的释放。该存储生命周期保护只在主机准备捕获时执行，不增加图内同步或物理工作。

同一准备事务内，GPU 精确比较初始化输入，相同输入的 packed 模板、初始 BVH 及不可变材料/邻接计划只计算一次。每个 world 的位置、速度、接触历史、矩阵值、PCG 向量和控制状态独立分配；共享计划不得包含可写物理状态。输入不同或材料修订不同则独立生成。仅返回等价性布尔与容量元数据，不使用有碰撞风险的哈希替代完整相等检查。事务结束释放缓存持有的模板，reset/重建重新建立该事务；不得以长期缓存隐式忽略用户修改。

2026-10-15 设备调用清理：warp投票、匹配、shuffle、同步与整数位计数优先用
TileLang原生接口，保留原32位mask和参与线程集合。统一身份的64位support最小值
用原生relaxed atomic_min，保持无符号顺序；不得改成有符号排序或增加同步。
该接口替换不改变任务、访存所有权或归约次序；不能据此宣称跨后端已全部支持。

空碰撞规模不等于空动力学：没有几何顶点时不启动逐顶点health检查，刚体/关节状态仍由既有组件推进与诊断；查询计划为空时不发射该遍历，保留共享候选过滤及发布边界。此判断只使用准备阶段已知尺寸，不增加运行时回读或空任务kernel。

## 组件生命周期的唯一实现

6D刚体与ABD保留各自的状态表示、质量/正交势和数值程序；它们共享表面工作区、关节安装、world状态视图登记、PCG绑定、状态调用与表面发布的生命周期。共同逻辑由同一owner基类负责，子类只定义模型专属分配与程序绑定。抽象仅在准备与主机调度层执行，不新增设备阶段、复制、参数表或同步；保留初始化顺序及每个既有程序的实参。准备后的kernel调用直接持有固定实参，不在图重放时查找字段。

生产物理顶点保持模型输入顺序。移除已不被Simulation使用的color_spatial重排、双向置换与兼容入口；位置、速度、力、目标和诊断直接使用同一编号。查询内部排序不受影响。BSR始终每world一个连续batch，移除被强制覆盖的group_size参数及无效的跨world拓扑分桶；独立batch仍共享Initialization的不可变计划，serial/concurrent调度保留。旧group_size/vertex_order参数不再接收，不设置静默忽略或旧版回退。

组件持久状态的布局由所属组件schema唯一定义，batch统一执行首次分配、重建保留及world视图回绑。地面始终有一个状态owner，零地面以零长度数组表示，不另建虚拟地面状态。空地面不启动地面表生成/计数发布。组件阶段在准备时绑定固定实参；主机抽象不得增加设备拷贝、图内查找、kernel或同步。

搜索缓存自行绑定其覆盖判断、查询、refit/grow与几何发布阶段；DAT调用搜索接口，不从外部覆写这些内部方法。该所有权调整保持既有缓存有效性、查询策略、trace标签与GPU执行顺序。

接触slot owner自行准备清理、历史完成和退役调用；退役由当前装配接口提供，DAT不重写slot内部程序表。模型原始字段提取及生命周期固定调用共用实现，6D/ABD专属数值初始化保持独立。BSR运行时视图从装配schema形成，不再另维护一套同名张量形状；视图只改变主机描述，保持地址、类型及GPU调用顺序。

顶点预测与地面完成的参数由VertexComplete准备，Anchor按字段名绑定，不允许外部依赖ABI位置替换实参。关节DAT的主机工作区分配与设备声明共用JointDat schema；该schema不引入设备指针表或运行期布局解析。

四面体模型与软体夹爪是保留功能。代码清理不得以当前求解器的支持缺口为由删除模型构造、材料准备、表面提取、上传字段或相关工具。当前BSR对非空四面体材料的装配限制应作为独立的实现缺口记录，不得在模型边界禁止读取、构建和检查这些模型。

接触几何组件统一提供batched数据的world视图；调用阶段不重复维护flatten/切片布局。mesh与地面AL投影响应由同一数学宏提供，装配与历史更新只处理各自输出；保持现有舍入、累加顺序、零力曲率规则和设备阶段。上述抽象在构建时展开，不引入设备数据副本或新同步。

接触响应只在既有刷新/发布阶段形成装配输入；PCG初始化消费已发布输入，不再依据就绪标志重新计算整批接触响应。面积分摊在刷新边界完成一次。直接调用矩阵重装配使用当前冻结输入，不能隐式刷新接触或重置接触索引。

短模板清理采用编译期的组件方法、工作区结构体或数学宏：记录字段的逐元素复制、局部工作区分配、相同归约比较、叶节点几何准备和模型参数打包各只有一处实现。调用方保留原有执行条件、线程索引、缓冲区布局、同步与算术顺序；不以合并模板为由合并不同阶段、改变求解方法或删除模型类型。


组件输入的构建期投影和准备期视图共用同一schema：batch提供积分与几何状态，消费组件只选择字段或明确覆写所属状态；不得再复制一套形状清单。地面持久状态与发布输入由同一owner提供。刚体表示的专属数值计算保留，共同状态绑定和表面发布的固定实参由共同生命周期准备；推进时仅选择既有阶段，不重新整理长参数列表。关节DAT覆盖工作区归DAT所有，普通ABD不分配该专属工作区。无刚体时的公共姿态输入采用零长度body轴，不能用一个虚构body维持另一套形状解释。以上变更不增加GPU数值阶段或同步，不改变既有状态转换和数学规则。

控制流在准备阶段按已有模型及预算绑定固定执行步骤，推进阶段不重新解析字段、建立tensor视图或套用仅用于转发的owner。DAT状态与传播同属一个owner；搜索缓存同属一个owner，负责覆盖判断、原有refit/grow选择、查询与几何发布的完整顺序。接触刷新与装配直接持有已准备的阶段调用。此整理不改变原有数值程序、实参地址/视图、trace标签、控制标记的消费/清除时机或GPU依赖边界，也不将不同轮的状态提前计算。

控制器绑定返回准备好的原生调用序列；设备帧owner直接执行它，不再建立只持有参数并转发apply的第二个控制器owner。记录初始帧与后续帧的实参在准备时分别固定。粒网传输同样在所属owner准备固定输入、视图与标量，推进时不再通过动态参数适配器追加实参。此接口整理保留原生调用次序、缓冲别名、错误锁存、图捕获恢复与显式导出边界，不改变设备数值阶段。

完整求解器由一个重建入口安装模型、PCG及双状态owner；不提供只安装local组件再由另一入口补装双状态的独立生产链路。PCG直接持有已绑定的求解调用，MPM所需的原域约束后处理在准备时附于同一调用序列，不在每次求解时分派。保持原有world安装顺序、RF历史清理及重建失效规则。

内部求解配置和持久状态由预配置、有静态字段类型的dataclass表达。模型及运行组件使用直接属性访问，不以getattr/setattr/hasattr、字符串拼接或字符串字典执行状态探测、字段传递或阶段分派。编译及文件边界所需的ABI字段标签不是在线状态路由；不得用vars()[name]或attrgetter替代原反射访问。该结构重构保持原模型类型、张量布局、状态转换、GPU阶段和算术。

Anonymous namespaces are not component state or call interfaces. Compile-time
arguments used only as local values are declared directly. Shared records have
named dataclass definitions; no temporary anonymous argument bundle is expanded
again by the runtime workflow.

DAT refinement 的缓冲区由单一普通类 owner 持有。设备阶段复用同一 owner 的字段定义，普通主机状态与编译期符号状态不维护重复记录。原生编译边界允许直接使用 TVM 的参数声明 API；不得引入自定义字段解释器、字符串路由、匿名参数包或每阶段重复拆装。此次结构整理保持缓存、轮数、阶段顺序、GPU 算术与同步不变。

Refinement 使用普通类，字段直接定义为原生 T.Tensor/Var，不用 dataclass、重复类型注解或自定义字段类型。运行实例初始化一次持有所需 buffer；构建端读取原生声明并按属性名命名，迭代不扫描声明。
Refinement 的构建变体在方法上通过已有 variants 声明；构建端统一 export_methods，禁止再逐方法编写 *_program = variants(...)(T.prim_func(...))。统一导出保留既有产物符号名，运行调度使用生成的具名成员。

Refinement 的状态、初始化、调度、设备方法和统一导出同置于 contact/dat_refine.py，不拆分 data 文件或单独的导出套壳。
DAT 模块沿用 Refinement 的普通类组织：原生字段声明与方法同置，统一导出方法；逐文件迁移时保持实际计算流程，字段继承引起的 ABI 重排必须同步构建与绑定，辅助几何宏不为形式而包装成无状态类。不可用新的字符串参数语言代替旧转发层。

DAT 的 Previous、Next、Caps 由共享 Propagation 基类声明，初始化、发布和 refinement 继承；原生参数按基类在前、子类在后的确定顺序导出，调用端同步更新。仅构建和一次性绑定读取继承声明，GPU 阶段不增加访存、分配或同步。
DAT 的 Previous/Next 与 Caps 分层继承：只使用迭代值的预测几何不携带 Caps。准备与发布共享 Acceptance 原生字段；关节行生成、传播和完成共享 JointIteration 的行及迭代状态。继承不引入未使用参数，ABI 重排同步全部绑定。
预测几何直接由成员 scan_geometry 启动，emit_pair 为绑定到同一 owner 的设备成员，只接收 per-world 视图与本次接触标识。不得重建整组 DatAcceptance 参数记录。TileLang 原生 macro 的 Python 方法绑定使用标准 partialmethod，无运行时包装或参数扫描。
Cache 的页链、页池、分组索引/计数与候选队列各自声明共同字段；阶段类按实际所需组合继承，导出的 buffer 集合不得因复用而增加。retain_row 属于可写 cache 的成员，直接复用自身数据。

DAT runtime ownership: Refinement owns acceptance buffers and the direct prepare/search/propagate sequence; SearchCache owns search motion and alternate tree bounds and references the original batch. No intermediate object impersonates a batch. Native calls bind once to their owning fields. Removing RetainedDAT does not change stage order, propagation passes, arithmetic or capture coverage.

Search 的共享输入由基类只读属性直接引用 batch/cache，只在原生调用绑定时读取，不逐阶段复制字段。Refinement 是唯一 DAT 运行对象，同时持有接受状态与细化工作区；不构造第二份 Acceptance，不复制其字段。

查询公共原生字段由 QueryTree、PairQuery、QueryGrowth 继承；PairFilter 只持有单 world 视图，直接访问 owner。PredictionGeometry 不构造运行时输入副本，预测调用直接绑定 Refinement。
关节块运行调度由 BlockPropagation 持有双缓冲，JointBlockAcceptance 继承并直接绑定具名阶段。共享输入直接引用 DAT/body owner，不经 values 字典或参数包；奇偶代、单块轮数及每两轮条件图 gate 保持不变。

RefinementKernels 保存原生符号声明与设备方法，Refinement 继承其实现并用只读属性访问原 batch/body/cache；运行时不复制共享字段。无刚体场景的 ABI 占位缓冲由 EmptyBodies 一次分配，并纳入捕获快照。

接触刷新沿用 DAT 的 owner 原则：geometry/history 直接引用所属组件，不创建 named_values 合并字典或逐字段临时包。清理、完成、出生分别是明确的阶段，不通过字符串 mode 分派。保留原阶段顺序、条件、实参地址和设备运算。

接触状态运行访问由 ContactAccess 直接引用原 batch/history；ContactSlots 与 ContactArea 复用该接口，不复制共享输入或建立 values/tensors 代理。ContactHistory 的字段引用不可变，张量内容保持可写；批量堆叠与 world 切片由容器负责，world 切片共享同一批量存储。接触原生阶段共享 GeometryFields/HistoryFields 声明，发布宏直接消费所属阶段；无需重新构造字段副本。原生数值接口删除后，增量 AOT 构建同时清除对应生成导出，不保留兼容调度入口。

接触发布链按共享职责继承身份维护、几何结果和装配输出字段；阶段只声明专有输入，不因继承增加原生参数或运行时复制。

求解器预测与完成阶段直接通过具名 AOT 绑定访问其 owner；公共刚体状态由同一只读访问基类提供，不构造临时命名字典，不按源码哈希选择调用签名。保留既有无刚体、6D、ABD 变体及阶段顺序。未被调用的重命名/前缀接口直接删除。

积分逐 world 视图由 IntegrationState.world 提供，包含力、重力、速度和运动学目标；不得经 SoftState 展开或读取不属于积分状态的字段。

BSR 装配阶段直接通过具名 AOT 接口绑定现有 owner；阶段顺序明确写出，不通过源码哈希推断 ABI，不用字符串阶段表或逐变体重复参数展开。绑定一次捕获所需张量与标量，执行时不增加对象构造、访存或 kernel。

模型生命周期、关节、线搜索和网格装配沿用相同的 owner 直接绑定约定；变体改变原生参数集合时由已有生成绑定处理，不手写条件参数元组。缓存的视图和独立阶段状态由组件持有，禁止构造调用专用命名字典再逐项取回。

Vertex prediction/completion use class-owned native declarations and exported member methods. Their shared rigid state is configured once for the selected representation; prediction and completion preserve their existing GPU execution and state transitions.

BSR support stages bind the existing assembly data owner directly. Compile-time stage selection may prune unused native members, but must not construct a second runtime parameter/state packet or introduce additional GPU stages.

BSR numerical and material stages consume the assembly owner's data members directly, sharing declared native data where their storage overlaps. Member export must retain each stage's variant choices and device computation.
