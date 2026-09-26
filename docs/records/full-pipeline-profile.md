# 正式两线程local与性能结论

2026-09-26 用户要求移除计时插桩，后续仅用Nsight，并分析剩余阶段的缓存/访存/空闲warp：

- [x] 移除当前全流程及临时local核查中的计时event；只保留生产跨流依赖event。全流程入口改为Nsight采集、NVTX范围和原始样本导出。
- [x] 以已有同次Nsight trace更新local差距与剩余热点；不新增参数扫描。
- [x] 按源码数据流、缓存工作集、有效工作量和融合条件给出优化顺序，区分已测与推断。

2026-09-26 local差距核查：

- [x] 同一正式实例、同一入态，对比正常图、仅local边界计时和稀疏采样，量化计时扰动。
- [x] 提取真实轮中入态，对比正式local的固定状态单测与完整流程；保留接触响应及原八色，记录口径限制。
- [x] 给出可归因的差距与尚不能归因的部分，不修改生产路径。

2026-09-26 追加请求：更新完整仿真具体步骤timing。范围为当前正式compact2、8 worlds、每子步50 sweeps；契约见contracts/compact-local.md。

- [x] 重新采集正常完整step与GPU配对时间、各步骤插桩时间及调用次数。
- [x] 更新明细、并发区间和图；区分正常延时与插桩开销，不重复累计嵌套/并行区间。

2026-09-26。用户选择保留每顶点两worker、增加驻留warp，并要求清理废案后commit。

- [x] 正式compact2使用TileLang官方最少6 blocks/SM编译提示，先提交generic再提交uniform；数值body、材料、动态接触和per-color DAT保留。
- [x] GPU同状态、真实状态与既有生命周期验证；完整流程计时和未解决热点保留。
- [x] 核实旧接触缓存、调度回退、驻留度和翻倍点数；临时扫描/对照代码移除，样本合并为compact-performance-results.json。
- [x] 本轮清理后引用、语法和保留检查通过。

## 正式路径与验证

默认Simulation/两个CLI采用compact2，split显式保留FP32对照。world独立数值；FP32主状态直接绑定运行时布局，Q16在预测和每色apply更新。材料/rest编辑、reset和拓扑替换重建受影响plan/图；动态接触刷新不使用fixture固定列表。

现有cloth/tet/异构world及接触移除/重生、材料编辑、拓扑替换、reset验证见compact-runtime-results.json。增加驻留提示后，真实8world×6603同状态16次local相对同编码direct最大更新差2.3283064e−10m。随后连续3个dt1/480、50sweep子步均有限、根部误差0、负tet0；最小体积比0.31856/0.42776/0.43423，各world最大位置差0.378/0.714/1.631mm。未宣称长程稳定、逐位动态等价或抓取成功。

实际正式uniform/generic均80registers、每线程48字节local-memory、12KiB shared，最多6 blocks/SM。编译提示通过后端macro使用官方annotation，不修改生成CUDA；spill代价保留。契约compact-local.md；证据compact-residency-runtime-results.json；保留GPU入口tests/check_compact_runtime.py和tests/check_compact_grasp.py，按既有guard限时/限内存运行。

## 旧基线与调度

统一8world×6603、原八色、固定Q、response+local；不含准备/DAT/apply/dual/搜索/积分。六组交错中位数：

|版本|μs/轮|
|---|---:|
|旧接触缓存单线程|279.417|
|新单线程direct|270.909|
|两线程，原提交顺序|292.627|
|两线程，先提交generic|238.312|

先前“新单线程底座变慢”的判断错误。旧response、ContactData、ContactPrevious增量和ContactH已接入；此对照两边均使用同一按色ContactJobs。Nsight显示两分支时间218/253→140/188μs，但重叠215→51μs，抵消了收益；只换提交顺序后恢复净提升。同状态50轮换序结果逐位相同。历史576.717μs是另一张local-only图，不能用来计算真实response+local的加速比。

## 驻留warp与工作量

相同8world的驻留提示1→6：实际活跃warp/scheduler3.221→4.075，可执行warp0.741→0.833，issue-active39.71%→43.98%，warp指令16.805→18.055M/轮；同批264.642→251.378μs，减少5.0%。计算/带宽未饱和：换序版NCU的FMA管线活跃10.95%、L2吞吐5.09%、DRAM吞吐1.03%；这些是插桩计数，不是未插桩FLOP比例或速度上限。寄存器减少增加了spill和指令，不能称为无成本增加warp。

翻倍点数另一次同批计时，固定8world，两份不连接的原网格，保持邻接分布、八色和每顶点两worker；两份状态独立，无跨份新接触，response调用成本包含在内：

|版本|6603点/world μs|13206点/world μs|顶点吞吐增幅|
|---|---:|---:|---:|
|原两线程|262.664|436.756|20.3%|
|驻留提示6|237.271|423.454|12.1%|

翻倍输入GPU输出差0；此结果不代表连通网格加密，不能声称翻倍后已饱和。不同批次采样频率不同，不跨批推算回退或提速。原始样本、范围、NCU计数和二进制哈希集中在compact-performance-results.json。一次性历史/参数扫描入口已清理；历史实现可从git恢复，不作为正式路径保留。

## 当前计时口径与local核查

用户要求后续只用Nsight。全流程入口已删除CUDA计时event、阶段wrapper及sample-sweep计时；临时local event/list对照代码移除，原始样本归档compact-local-audit-results.json。生产CompactLocal的fork/done events只维持跨流数据依赖，未删除。后续使用 `bash scripts/profile_runtime_worlds.sh results/runtime-nsight --worlds 8 --sweeps 50`，由guard限内存/限时，Nsight捕获NVTX样本，SQLite导出GPU区间与kernel资源签名。旧记录中的event命令/数值仅为历史证据。新入口静态检查与既有trace解析验证通过，按用户“可以了”停止GPU对照，本轮未再运行新入口。

同一正式实例、同一入态、同次Nsight trace（results/compact-local-paired.nsys-rep）得到：

|范围|response μs/轮|材料/求解联合区间 μs/轮|local整体 μs/轮|
|---|---:|---:|---:|
|完整动态50轮|34.91|241.39|276.82|
|提取第26轮入态，固定Q/接触重复单测|36.87|237.44|274.86|
|同一固定态，仅改为紧凑接触列表|52.06|238.67|291.32|

完整流程local相对当前同态单测仅高1.96μs（0.71%），这次未观察到明显接入回退。两材料分支重叠分别215.31/214.01μs，未重复相加。以上是同次trace，不与不同频率下旧237–251μs推算生产回退。

此前event核查的同批固定态：正式算子整图270.32μs/轮；仅加外层event334.21μs；加内部event349.76μs，增加79.44μs。其parent local事件报340.69μs。旧342μs读数不能用来声称36%–44%的实际回退。稀疏只测一轮也会扰动该轮，不能因为整步扰动小就认为局部无扰动。

紧凑列表每world独立，实际每色656–862项，对比扫描容量16384；AllD/Factors/ContactH/ContactPrevious/ContactResponse均逐位相同。另一次无Nsight交错样本270.32→281.46μs（更慢4.1%）。同次Nsight表显示差距主要落在response，其网格1024→54 blocks、寄存器39→46；原因不能仅凭数量认定为cache miss，需counter才可区分访存分散和驻留影响。列表构造不计时，尚且没有收益，因此不采用，CP2不再以“列表一定提速”为前提。

## 完整流程（Nsight）

8 worlds×6603点、原八色、dt=1/480、50 sweeps、正式两worker/驻留提示6/generic先提交。原抓布frame109入态、frame110根部目标，warm一次后恢复入态。当前trace完整GPU区间 **31.562ms**（NVTX主机范围34.168ms），是一个Nsight样本，不覆盖长程运动/JIT/渲染。2851次kernel执行的时间并集31.460ms（99.675%），完全无kernel在执行的间隙仅0.102ms；kernel在执行不等于SM/warp/算力饱和。

|步骤|50轮合计 ms|摊销 μs/轮|
|---|---:|---:|
|local incl response / joins|13.841|276.82|
|search / geometry / CSR / history|8.444|168.88|
|apply incl Q16|5.879|117.59|
|per-color DAT|1.386|27.71|
|dual / snapshot / index|0.963|19.25|
|contact cache refresh|0.804|16.08|
|material tables / prior|0.092|1.83|
|zeroing|0.046|0.91|
|integration / health|0.036|0.71|
|local区间以外的kernel间隙|0.073|1.45|

local区间含response到两分支结束之间的少量间隙，其余按kernel时长；不用全kernel累计时长替代关键路径。证据compact-runtime-profile-results.json含资源签名、逐轮local区间、第26轮真实kernel时间线；figures/compact-runtime-profile.png/svg已替换event图。

## 剩余开销与优化顺序（建议，未改生产）

|优先级|已测/源码事实|具体建议|预期收益的边界|
|---|---|---|---|
|1 apply读写布局|401次全顶点扫描5.879ms；26regs、413 blocks/调用，工作量充足；FP32 world-major与Q16跨world连续布局不一致|用tile连续读取每world的D/reference，片上换布局后向量写Q16，FP32状态连续写回。保留两套布局的读者，不改变local数据模型|先降低内存事务放大；需NCU读写sector/有效字节验证，不能把逻辑流量当作DRAM实测|
|2 apply无效更新|每色仍写全6603点；DAT只改变候选端点，其余非当前色的Q/D原值不变|更新集合取当前色并DAT全部候选端点；预测仍全量，加入去重和集合构造成本，按拓扑/候选变化更新|当前约180 DAT候选，平均上界约N/8+4C=1545点，约为全量23.4%；这是工作量上界推算，不是已测提速。必须包含未激活AL接触的DAT候选|
|3 coverage guard|8个blocks（每world一个）串行扫描6603点，50轮0.816ms；24SM最多用8SM，不是寄存器限制|每world按顶点tile并行计算覆盖标志，再小规模归并control；或者由全量apply的最后一色输出覆盖信息|目标是缩短串行扫描，新增归并成本必须计入；若采用稀疏apply需重新定义如何完整检查覆盖，不能机械融合|
|4 contact prefix|每world一个block做8192项scan；8blocks、72regs、32KiB shared，总0.694ms|分块scan/小表scan/回填offset的层级算法，保持实际CSR排列约束|同样存在网格不足；新dispatch成本需抵扣，不先扫blocksize参数|
|5 narrow phase|cached emit 2.212ms、118regs；VT/EE两种几何路径内联，邻点gather和分支长|按已有pair类型分队列/静态程序，保持各world独立；减少分支和同时存活临时量，再考虑按primitive分组复用邻点|类型分组可能降低分歧，不能预先承诺降低寄存器或cache miss；以实际编译资源和sector为准|
|6 接触准备融合|独立contact_prepare0.804ms。history已加载normal、old_q、weights和material，并生成contact_params|在history输出时直接生成ContactData；把ContactH清零并入已有vertex clear、Previous清零/ColorMask写入放在CSR scatter的所属slot|有具体可消除的写后重读；不能直接在窄相位完成全部准备，因为history随后仍会改contact_params。CSR prefix仍需完成再scatter|
|7 历史复用|history匹配0.623ms，dual/保存/index0.963ms；持续接触仍做hash匹配和历史复制|缓存稳定身份到slot映射，仅新生/消失重建；每轮仍更新dual/摩擦与法向变化|先测身份稳定率、搬运量与hash探测长度；不能冻结动态接触或把candidate复用误当成contact复用|

apply最低逻辑流量：每顶点读D12＋reference12＋factor4，写D12＋Q12＋Q16八字节＋factor4，共64字节；8×6603×401共 **1.356GB/子步**。这些数组总工作集仅约2.54MB，能放进32MiB L2，但并不保证每条load/store高效。当前lane跨world访问world-major标量，同一warp单个坐标指令的32B sector需求可达理想值约4倍；Q16标量store也需核实是否合并为向量。这是地址布局分析，不是本轮NCU实测。没有证据说DRAM带宽饱和，也不应再次泛称“GPU没有工作”。

搜索细分：coverage0.836ms、commit0.065ms、refit0.254ms、grow0.246ms、cached query2.424ms、窄相位2.212ms、plane0.857ms、CSR0.927ms、history0.623ms。query的2.181ms集中在子步预测初次重建，不能将整项描述成50轮重复BVH成本。

仅消除已观察到的kernel间空档，收益上限约0.10ms；融合的主要价值必须来自省读写/重复装配。apply若实测减半，整步31.56→28.62ms（约1.10倍）；即便local外开销全部消失，仍剩约13.84ms，因此剩余阶段优化不可能单独兑现8000 world-substeps/s。下一次验证应只针对首项apply，Nsight Systems看整步净收益，Nsight Compute看global/L2/DRAM sectors、stall、eligible warps和编译资源；不再用event包装微kernel，也不以occupancy代替吞吐。

|id|severity|finding|evidence|suggested action|done-status|user-action|
|---|---|---|---|---|---|---|
|CP1|P1|正式动态路径相对旧版的净提速未完成验证|换序固定状态238.312μs；完整动态范围不同|保留旧基线范围，验证完整动态路径|open|用户要求判断兼容性|
|CP2|P2|动态response扫描容量，未保留紧凑按色任务列表|cap16384；本轮独立world列表656–862项，固定态反而慢4.1%|保留原路径；后续需证明局部性/调度净收益，不以减少任务数代替验证|open|用户要求判断能否接回|
|CP3|P2|apply占显著时间|当前Nsight5.879ms；逻辑读写1.356GB/子步|先连续tile读写，再研究当前色并DAT端点稀疏更新，保留DAT完成依赖|open||
|CP4|P1|未饱和，增加驻留时引入spill|80regs，48字节local-memory；指令增加|减少临时量同时存活，进一步收益需独立验证|open|用户选择保留，停止当前探索|


前次1379469清理验证：移除历史/驻留扫描参数和专用脚本、重复SAT/MILP脚本及未采用的DSATUR GPU路径；生产数值代码未变。所有256个保留Python文件语法解析通过，修改文件Ruff与diff检查通过，无已删除模块/命令的活动引用。染色证书测试通过（30点5色0解、29点120解、完整网格6色逐单元合法）；保留GPU适配器一次同状态检查最大更新差2.000888e−10m，ContactPrevious差0，ContactH差0.00048828/峰值8079.524。没有再次性能扫描或CPU物理解算。
