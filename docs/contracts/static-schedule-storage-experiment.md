# 静态调度与FP16向量存储（独立实验设计）

2026-09-26，用户要求进一步使用FP16、规划存储和向量加载。本文件定义独立实验，未接入生产默认。保留非线性逐色VBD、原材料/接触力律、per-color DAT；关联项改为两分区累加，允许FP32求和重分组；不加阻尼、位移限制或冻结状态。

## 数据与生命周期

FP32主Q、速度/预测量、接触几何/dual/响应/累计H、DAT系数、RHS/H累加与3×3求解保持FP32。材料从FP16 Q副本求值属于新增数值近似；中心与邻点均读取同一编码状态，惯性/接触使用FP32主状态。不得只量化邻点而让中心混用另一求值状态，也不得宣称全求解器与FP32等价。

每world持有固定平移原点O；用公共、二进制幂编码尺度S编码h=FP16((Q−O)/S)，Qhat=O+S*h。所有材料顶点在同一world坐标系，材料内部只需S*h的差，O在平移不变公式中抵消；接触及惯性不走这条近似。S用于数值范围，不增加FP16有效位。正常范围内按最近舍入，单轴编码误差上界约为|Q−O|/2048（另有subnormal绝对误差与FP32编码算术误差）；例如0.1m半径约49μm上界，不能从流量收益推出运动精度合格。原点/尺度由实验初始范围设定，元数据变动必须在颜色开始前统一重编码。有限/溢出诊断失败中止实验，不做静默clamp或使用旧副本。

预测/状态恢复/外部编辑后初始化Q16；每色原DAT之后的apply以最终FP32 Q写回Q16，仅更新实际写入的顶点，不新增每sweep全图压缩kernel。计算顺序为local→DAT→apply32+encode16，下一色读取最新副本。物理prior在原substep准备阶段直接生成FP16 residual；不添加逐sweep解压全图buffer。材料/rest修改只重编码受影响字典；撕裂/材料身份分裂/塑性改变去重身份后重建相关binding和program实例。增量重建成本属于未来实施验证。

## 存储布局

物理顶点顺序保持拓扑/空间局部性；同类vertex/program决定job分组。静态binding直接存物理ID，运行时不串接外部ID→物理ID→邻点ID多级查找；主状态、FP16副本与拓扑引用采用一致物理编号。多world共享拓扑/程序，数值均独立；拓扑不同的world不强行共享binding。

记录布局统一为[record, world-pack, world-in-pack, vector-field]，world相邻，记录与向量块起址按8或16字节对齐。拓扑规模、world数与记录数量只影响外层步长和掩码，不写死线程/warp角色。以下字节均为每record、每world：

|数据|主段＋尾段|字节|目标载入|
|---|---|---:|---|
|材料Q16|half4=(x,y,z,pad)|8|一次64bit|
|膜prior三个对称metric residual|half4|8|一次64bit|
|弯曲prior|half角差＋uint16 Valid|4|一次32bit|
|tet prior六个metric residual|half4主段＋half2独立尾段|12|64bit＋32bit|
|膜rest五项|half4主段＋half尾段|10|64bit＋16bit|
|tet rest九项|half8主段＋half尾段|18|128bit＋16bit|
|弯曲rest两项|half2|4|一次32bit|
|膜/tet材料表五项|half4＋(half第五项,uint16原始启用/阻尼标志)|12|64bit＋32bit|
|弯曲材料两项|half2＋uint16标志独立尾段|6|32bit＋16bit|

主段和尾段分别分配，因此9个half不补成16个，5个half不补成8个。Q的pad是真实开销，8B相对原12B只减少1/3。副本只存压缩值，不存FP32解压副本。几何既有FP16不再重复算减半；tet独有原始volume继续FP32。材料字段用每类/字段固定二进制幂归一化；接近1的派生alpha保存alpha−1再恢复1，避免直接舍入成1。派生量仍在原准备阶段计算，不把除法重新放回每关联项。原始正刚度/阻尼判定存入标志；不以量化是否舍入到零定义新的启用条件。材料数值量化误差仍须报告。

tri/tet prior按现有数学定义的metric−I编码并在消费时恢复I；弯曲按prior角−已解码rest角编码，不引入新wrap规则。scale和residual编码由原GPU准备算子融合完成。输入编码与原FP32历史不等价，不复用旧FP16质量结论作批准。

## 静态访问和片上寿命

每种程序固定角点位置、参数槽与邻点别名，统一材料计算主体。每vertex/world由两个worker分别处理偶数/奇数关联项；参数表首次加载到shared，uniform完整邻点别名缓存由两个worker共享（当前fixture最多13个half4），generic共享中心Q16，其他角点沿原路径读取。只在消费点转FP32，禁止整表/邻点全局展开。world数值独立，不使用Tensor Core或half算术。

FP16乘积先舍入为FP16、之后转FP32累加不满足本次FP32计算要求。边差、F、梯度、sqrt/log/atan2、H/RHS与求解均按FP32；残差偏移项在消费时恢复，不能将编码残差当成原值相乘。

常用程序按颜色、program组成block，允许同block的vertex绑定不同参数；block字典和逐vertex槽映射负责查找。未选中的结构走单独通用实验kernel，使用相同编码与FP32公式；不得静默改用旧FP32材料输入掩盖误差。编译失败时直接报错，不自动回退生产路径。首次实现重建完整实验plan以处理拓扑/身份变化，增量重建尚不承诺。编码越界/非有限状态通过GPU错误标志报错；不得声称CUDA graph已经入队的后续操作会被该标志自动取消。

同色program之间不建立数值依赖：共同等待本色response后并行执行，全部完成后才允许DAT/apply。每个vertex只属于一个program实例，其AllD、ContactH及contact-incidence历史写入互不重叠；local期间Q不变。GPU图用uniform/generic两个独立分支实现此偏序，不改变跨色顺序。

常用program编译为block级只读访问计划，由统一kernel共享三种材料计算主体。kind/corner/参数槽/邻点别名来自拓扑规划，计划首次载入shared，关联循环不展开复制材料公式。uniform在关联循环前按实际别名数预取完整邻点缓存，两worker共同读取；无跨vertex通信，不新增逐关联CTA barrier。数值仍逐world独立。

常用program非空block按颜色合并发射，未覆盖部分继续同编码通用kernel。两个算子同色并行、DAT前汇合，跨色顺序不变。网格只覆盖各颜色非空block前缀，数组步长保持编译时分配尺寸。以完整同编码50轮对照、机器码大小/无spill、基线计时及指令获取计数器验证；不把空槽减少或理论shared带宽当成实测收益。

字典参数同样按首次/末次使用安排，不生成逐关联项global数值副本。向量读取按逻辑vertex/world所有者完成，不安排独立producer warp，不引入逐关联项shared队列/barrier。TileLang表达连续2/4个uint32或对应half tile读取，是否生成64/128bit机器指令需验证；向量化不自动减少总指令，FP16解包/FP32转换/scale成本需单列。

本fixture的物理vertex、element及字典ID可用uint16，保留0xffff哨兵；超过范围时在拓扑规划时选择uint32格式，禁止截断。邻点binding和element binding分流，按固定消费窗口成对/成组读取；主路径只读取必要字段。组头、全局偏移和计数保留uint32。小表rowID成对打包，不复制到每world。向量尾部padding和无效world掩码计入预算。

## 验证和采用边界

首先生成代码确认向量宽度、真实global/shared读取、数据所有权、无spill、寄存器存活和CTA驻留；保留原资源保护，不扫描world/线程参数。随后GPU同状态比较：原FP32求值用于报告近似误差；相同编码的FP32解码控制用于隔离布局/调度错误。继续50sweep原预算逐色演化、运动/接触/抓取检查，计入prior编码、Q副本初始化与每色apply写入成本。无CPU物理验证。

尾块、字典/映射、解码与dispatch均计入成本。此次未承诺达到性能目标，未批准生产采用。


## 唯一保留的local配置（2026-09-26）

用户选定2线程并要求删除废案。128线程/block：8vertex×2关联分区×8world。材料关联序号和接触CSR相对序号均按mod2分配，每项只计算一次。各worker独立累加材料f/H与接触f/增量H，写shared后统一同步，owner按0、1归并，旧ContactH只加一次；每incidence历史由唯一worker更新，惯性和3×3求解每顶点只执行一次。同步必须处于一致控制流。

direct仅保留为源码生成与GPU数值校验基准，不作为另一候选或自动回退。删除4线程、32/64线程拆块、tile/native异步流水、逐program独立展开的构建/运行分支与产物。不改变生产仿真接口；完整动态接入仍属未完成工作。

诊断入口默认2线程，可选1/4个独立6603顶点组件，world数与存储间距均8。这是固定状态local验证，不称完整sweep或高world并发验证。GPU检查每组件proposal全部3n×world分量（最大绝对差≤1e−6m）、非有限数、接触历史和累计H。清理时优先保持已验证生成源码hash，执行一次有界GPU检查，不重复性能扫描。
