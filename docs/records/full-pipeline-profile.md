# 正式两线程local与性能结论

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

## 完整流程与未完成项

当前正式版本1379469：8 worlds×6603点、原八色、dt=1/480、每子步50 sweeps、每点两worker、最少6 blocks/SM提示、generic先提交；启用search reuse、local DAT与fused history。读取原抓布frame109的q/v和frame110根部目标，先warm一次，再从同一保存状态重复5次完整子步。包括动态接触检测、历史、材料、local、DAT、apply、dual和积分；不含初始化/JIT、目标构造上传、状态恢复或Viser渲染。不是长程动态平均。

正常公开step中位数 **32.905ms**，同次GPU **32.804ms**；GPU五次范围32.762–33.079ms，公开step范围32.872–33.181ms。约 **243.12 world-substeps/s**；相对8000目标仍差32.91倍。正常整步除以50为 **658.10μs/轮**（含整步摊销），不能和local-only约250μs直接比较。前一组GPU-only样本32.380–40.861ms波动明显，不采用其34.864ms中位数代表稳定延时。

插桩GPU五次中位数41.401ms；以下明细来自最后一次 **41.496574ms** 的同一replay，较正常配对GPU中位数高26.5%。嵌套parent/child不重复计时，uniform/generic重叠不相加；不得按比例缩放成未插桩阶段耗时。

|阶段|完整50轮 ms|除以50 μs/轮|插桩总时长占比|
|---|---:|---:|---:|
|local（response＋材料装配/求解＋汇合）|17.117|342.35|41.25%|
|apply＋Q16（含预测）|7.521|150.43|18.13%|
|搜索/几何/CSR/历史匹配|9.914|198.27|23.89%|
|逐色DAT（含预测）|2.192|43.84|5.28%|
|接触缓存准备|1.008|20.15|2.43%|
|dual/历史保存/索引|1.184|23.67|2.85%|
|材料表/prior准备（子步一次）|0.100|2.01|0.24%|
|预测/参考/速度/健康检查|0.061|1.23|0.15%|
|未包裹区间|2.399|47.98|5.78%|

未包裹区间含清零/调度/事件等，不能全算硬件等待。上述“每轮”是完整子步的摊销，预测与材料准备实际只做一次。

执行次序：预测/材料准备 → 预测接触刷新、DAT/apply → 50轮〔接触刷新/缓存准备 → 八色各local、DAT、apply → dual/历史〕 → 速度/健康检查。接触及积分细项如下（所有调用均处理8 worlds；调用数不是CUDA kernel数）：

|具体步骤|调用数/子步|合计 ms|平均 μs/调用|
|---|---:|---:|---:|
|integration/reference|3|0.056|18.77|
|solver material_prepare|1|0.100|100.35|
|search coverage|51|0.854|16.74|
|search cache commit|51|0.191|3.75|
|BVH refit|31|0.361|11.65|
|BVH grow|100|0.440|4.40|
|cached discovery|102|2.865|28.09|
|cached narrow phase|51|2.267|44.46|
|plane query|51|0.959|18.80|
|contact CSR|153|1.232|8.06|
|history lookup|51|0.743|14.58|
|solver contact_prepare|50|1.008|20.15|
|solver local|400|17.117|42.79|
|solver dat|401|2.192|5.47|
|solver prediction_apply|1|0.025|24.58|
|solver apply|400|7.497|18.74|
|dual/history snapshot|50|0.921|18.41|
|history index|50|0.263|5.26|
|health|1|0.005|5.12|

local每轮342.35μs进一步分为：contact response **52.90μs**，两材料/求解分支从最早开始到最晚结束的联合区间 **261.51μs**，剩余边界/分发/汇合 **27.94μs**。generic累计258.96μs、uniform累计234.67μs，其中重叠232.12μs；不能将二者相加成local关键路径。此处“材料/求解”包含加载、装配、3×3求解和执行等待，未单独测纯算术，也没有本轮NCU warp stall计数。

证据：compact-runtime-profile-results.json保留五次原始样本、步骤计数、配置与第26轮事件区间；figures/compact-runtime-profile.png/svg已更新。命令：`scripts/profile_runtime_worlds.py --pipeline compact2 --worlds 8 --sweeps 50 --repeats 5 --search-reuse --local-dat --output results/compact-runtime-profile.json`，通过既有GPU guard在1500MiB进程内存上限与180秒总时限内执行。保存的q/v起终点均有限；本轮没有重做收敛/抓取验证，没有与旧版交错测量，不能据不同批次31.439→32.905ms判断算法回退。

|id|severity|finding|evidence|suggested action|done-status|user-action|
|---|---|---|---|---|---|---|
|CP1|P1|正式动态路径相对旧版的净提速未完成验证|换序固定状态238.312μs；完整动态范围不同|保留旧基线范围，验证完整动态路径|open|用户要求判断兼容性|
|CP2|P2|动态response扫描容量，未保留紧凑按色任务列表|cap16384；每色实际约700–900|刷新时GPU生成独立world的按色任务列表，计入构造/失效成本|open|用户要求判断能否接回|
|CP3|P2|apply占显著时间|本轮插桩7.521ms|审查主状态访存布局及融合，保留DAT完成依赖|open||
|CP4|P1|未饱和，增加驻留时引入spill|80regs，48字节local-memory；指令增加|减少临时量同时存活，进一步收益需独立验证|open|用户选择保留，停止当前探索|


清理验证：移除历史/驻留扫描参数和专用脚本、重复SAT/MILP脚本及未采用的DSATUR GPU路径；生产数值代码未变。所有256个保留Python文件语法解析通过，修改文件Ruff与diff检查通过，无已删除模块/命令的活动引用。染色证书测试通过（30点5色0解、29点120解、完整网格6色逐单元合法）；保留GPU适配器一次同状态检查最大更新差2.000888e−10m，ContactPrevious差0，ContactH差0.00048828/峰值8079.524。没有再次性能扫描或CPU物理解算。
