# 正式两线程local与性能结论

2026-09-26 用户批准落实剩余优化；本轮先完成apply：

- [x] 连续FP32 tile读写、片上转布局与向量Q16写入；保留原数值映射。
- [x] 每色仅更新当前色或DAT候选端点，预测全量；候选成员集合按刷新重建，包含非激活接触端点。
- [x] GPU同状态/动态/生命周期验证；Nsight同实例交错对照旧apply、dense tile和稀疏tile，计入成员构造成本，按净收益选正式路径。

依据contracts/compact-local.md、math/runtime.md、math/per-color.md；采用既有数学算法开发技能，数学定义不改。coverage/CSR及窄相位后续项不与本轮apply同时改动。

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

用户要求后续只用Nsight。全流程入口已删除CUDA计时event、阶段wrapper及sample-sweep计时；临时local event/list对照代码移除，原始样本归档compact-local-audit-results.json。生产CompactLocal的fork/done events只维持跨流数据依赖，未删除。后续使用 `bash scripts/profile_runtime_worlds.sh results/runtime-nsight --worlds 8 --sweeps 50`，由guard限内存/限时，Nsight捕获NVTX样本，SQLite导出GPU区间与kernel资源签名。旧记录中的event命令/数值仅为历史证据。新入口保留无event口径；本轮apply使用独立的同实例Nsight对照入口。

同一正式实例、同一入态、同次Nsight trace（results/compact-local-paired.nsys-rep）得到：

|范围|response μs/轮|材料/求解联合区间 μs/轮|local整体 μs/轮|
|---|---:|---:|---:|
|完整动态50轮|34.91|241.39|276.82|
|提取第26轮入态，固定Q/接触重复单测|36.87|237.44|274.86|
|同一固定态，仅改为紧凑接触列表|52.06|238.67|291.32|

完整流程local相对当前同态单测仅高1.96μs（0.71%），这次未观察到明显接入回退。两材料分支重叠分别215.31/214.01μs，未重复相加。以上是同次trace，不与不同频率下旧237–251μs推算生产回退。

此前event核查的同批固定态：正式算子整图270.32μs/轮；仅加外层event334.21μs；加内部event349.76μs，增加79.44μs。其parent local事件报340.69μs。旧342μs读数不能用来声称36%–44%的实际回退。稀疏只测一轮也会扰动该轮，不能因为整步扰动小就认为局部无扰动。

紧凑列表每world独立，实际每色656–862项，对比扫描容量16384；AllD/Factors/ContactH/ContactPrevious/ContactResponse均逐位相同。另一次无Nsight交错样本270.32→281.46μs（更慢4.1%）。同次Nsight表显示差距主要落在response，其网格1024→54 blocks、寄存器39→46；原因不能仅凭数量认定为cache miss，需counter才可区分访存分散和驻留影响。列表构造不计时，尚且没有收益，因此不采用，CP2不再以“列表一定提速”为前提。

## apply优化结果（最终版本，Nsight）

正式compact2改用tile apply：按world连续处理FP32主状态，3KiB shared完成布局转换，Q16生成8字节向量store；每色只写当前色或DAT候选端点，预测全量。候选集合的clear/scatter成本已计入完整图。没有改变local、材料、DAT或dual方程。

8 worlds×6603点、八色、dt=1/480、50 sweeps；原抓布frame109入态、frame110目标，同一实例恢复入态，三版本正反顺序交错各5次。最终二进制结果：

|版本|完整GPU子步中位数 ms|401次apply中位数 ms|
|---|---:|---:|
|原dense apply|38.684|6.947|
|仅tile布局|35.841|3.728|
|tile布局＋稀疏更新（正式）|34.783|2.218|

apply耗时减少68.1%，完整子步减少10.1%，吞吐提高11.2%。各版本完整子步范围35.962–38.834/35.768–36.249/34.259–35.021ms；无锁频，不能将跨批次的绝对耗时变化归因于代码。前一次有限值检查版本同批33.523→29.927ms，完整收益方向一致；本文采用最终版本数据。

NCU同状态color0单次apply：global读sector 186545→73483（−60.6%）、写sector239368→42377（−82.3%）；L2 TEX读写sector合计286589→71031（−75.2%）。实际DRAM读写合计2.361→1.724MB，但缓存/频率未控制，此数不能外推完整子步流量。L2命中率84.70%→60.77%，请求总量仍显著减少。三版本均26regs、无spill；旧413 blocks，新207 blocks，编译器均选择128 threads。生成代码及哈希随原始结果保留。

active warps/scheduler 11.44→8.83，eligible 0.11→0.25；long-scoreboard占比45.93%→68.37%、barrier 0→11.05%，warp指令122185→166120。收益来自访存事务和无效写入减少，没有证据表明occupancy提高或等待被全部删除；stall百分比不能直接乘整步耗时。

GPU验证：合成状态预测/首色/末色逐位相同（各world独立DAT成员，含未激活AL接触）；真实50轮轨迹401次apply逐位相同；末顶点NaN/Inf/溢出均上报；cloth、tet、异构world、移除/重生、材料编辑、替换/reset对GPU oracle位置差0。独立3子步rollout均有限且无状态错误，但非逐位相同：原版自重复最大位置差1.705mm，新版对原版1.439mm。接触队列使用原子操作，独立rollout差异的唯一原因尚未隔离；不宣称长程运动等价或抓取成功。有限值生命周期验证在前一版错误检查上完成，最终版补查非有限值及完整轨迹。

证据：compact-apply-results.json；原始results/apply-paired-final.nsys-rep、apply-counters-final.ncu-rep；入口scripts/check_apply_pipeline.py（默认GPU验证＋交错NVTX样本，--counters仅采集三个隔离apply）。Nsight Systems采用cudaProfilerApi捕获、CUDA graph node trace，之后scripts/summarize_runtime_nsight.py解析SQLite。均通过既有guard限内存/限时运行，无CUDA计时event。

## 当前完整流程（Nsight）

下表选正式版本完整子步中位数对应的sample1；其中apply为该样本实际2.353ms，不是跨样本apply中位数2.218ms。GPU区间34.783ms，主机NVTX范围36.646ms，2851次kernel时间并集34.085ms、空档0.698ms。不是长程/JIT/渲染计时。

|步骤|50轮合计 ms|摊销 μs/轮|
|---|---:|---:|
|local incl response / joins|17.356|347.12|
|search / geometry / CSR / history|10.754|215.07|
|apply incl Q16|2.353|47.07|
|per-color DAT|1.454|29.08|
|dual / snapshot / index|1.138|22.77|
|contact cache refresh|0.879|17.58|
|material tables / prior|0.095|1.89|
|zeroing|0.048|0.97|
|integration / health|0.038|0.77|
|local区间以外的kernel间隙|0.667|13.35|

local按response到两分支结束联合区间计算，其余按kernel时长，避免重叠重复累计。compact-runtime-profile-results.json和figures/compact-runtime-profile.png/svg记录当前样本与第26轮时间线。

## 后续优化顺序（未实现）

以下细分时间来自优化前同次31.562ms trace，仅用于定位；当前全流程分布见上表。

|优先级|已测/源码事实|具体建议|预期收益的边界|
|---|---|---|---|
|3 coverage guard|8个blocks（每world一个）串行扫描6603点，50轮0.816ms；24SM最多用8SM，不是寄存器限制|每world按顶点tile并行计算覆盖标志，再小规模归并control；或者由全量apply的最后一色输出覆盖信息|目标是缩短串行扫描，新增归并成本必须计入；若采用稀疏apply需重新定义如何完整检查覆盖，不能机械融合|
|4 contact prefix|每world一个block做8192项scan；8blocks、72regs、32KiB shared，总0.694ms|分块scan/小表scan/回填offset的层级算法，保持实际CSR排列约束|同样存在网格不足；新dispatch成本需抵扣，不先扫blocksize参数|
|5 narrow phase|cached emit 2.212ms、118regs；VT/EE两种几何路径内联，邻点gather和分支长|按已有pair类型分队列/静态程序，保持各world独立；减少分支和同时存活临时量，再考虑按primitive分组复用邻点|类型分组可能降低分歧，不能预先承诺降低寄存器或cache miss；以实际编译资源和sector为准|
|6 接触准备融合|独立contact_prepare0.804ms。history已加载normal、old_q、weights和material，并生成contact_params|在history输出时直接生成ContactData；把ContactH清零并入已有vertex clear、Previous清零/ColorMask写入放在CSR scatter的所属slot|有具体可消除的写后重读；不能直接在窄相位完成全部准备，因为history随后仍会改contact_params。CSR prefix仍需完成再scatter|
|7 历史复用|history匹配0.623ms，dual/保存/index0.963ms；持续接触仍做hash匹配和历史复制|缓存稳定身份到slot映射，仅新生/消失重建；每轮仍更新dual/摩擦与法向变化|先测身份稳定率、搬运量与hash探测长度；不能冻结动态接触或把candidate复用误当成contact复用|

搜索细分：coverage0.836ms、commit0.065ms、refit0.254ms、grow0.246ms、cached query2.424ms、窄相位2.212ms、plane0.857ms、CSR0.927ms、history0.623ms。query的2.181ms集中在子步预测初次重建，不能将整项描述成50轮重复BVH成本。

下一项优先coverage分块归并，再做contact prefix。当前search/geometry/CSR/history共10.754ms；先针对只有8个block的串行扫描增加独立工作，再检查contact准备与history融合。不能将本轮apply提速外推到local，也不能据此声称已达到8000 world-substeps/s。

|id|severity|finding|evidence|suggested action|done-status|user-action|
|---|---|---|---|---|---|---|
|CP1|P1|正式动态路径相对旧版的净提速未完成验证|换序固定状态238.312μs；完整动态范围不同|保留旧基线范围，验证完整动态路径|open|用户要求判断兼容性|
|CP2|P2|动态response扫描容量，未保留紧凑按色任务列表|cap16384；本轮独立world列表656–862项，固定态反而慢4.1%|保留原路径；后续需证明局部性/调度净收益，不以减少任务数代替验证|open|用户要求判断能否接回|
|CP3|P2|apply布局和全量无效写入|最终同批apply6.947→2.218ms，整步38.684→34.783ms；401次同输入逐位相同|已采用tile布局＋当前色并DAT端点更新|done|y|
|CP4|P1|未饱和，增加驻留时引入spill|80regs，48字节local-memory；指令增加|减少临时量同时存活，进一步收益需独立验证|open|用户选择保留，停止当前探索|
|CP5|P2|独立动态rollout存在非确定性|旧版自重复3子步最大位置差1.705mm；apply同输入401次差0|单独隔离接触排列/归并等来源；不将其归因于apply|open||

前次1379469清理验证：移除历史/驻留扫描参数和专用脚本、重复SAT/MILP脚本及未采用的DSATUR GPU路径；生产数值代码未变。所有256个保留Python文件语法解析通过，修改文件Ruff与diff检查通过，无已删除模块/命令的活动引用。染色证书测试通过（30点5色0解、29点120解、完整网格6色逐单元合法）；保留GPU适配器一次同状态检查最大更新差2.000888e−10m，ContactPrevious差0，ContactH差0.00048828/峰值8079.524。没有再次性能扫描或CPU物理解算。
