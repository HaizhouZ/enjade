# 正式两线程local与性能结论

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

此前正式8world×6603、50sweep完整配对计时：GPU31.304ms、公开step31.439ms，约254.46 world-substeps/s，未达到目标8000。早期插桩图40.007ms，各阶段如下；与后期正常图不是同批速度比较。

|阶段|50sweep插桩ms|
|---|---:|
|local，含response与分支汇合|16.079|
|搜索、几何、CSR、历史匹配|9.570|
|apply＋Q16|7.511|
|逐色DAT|2.196|
|dual/历史保存/索引|1.186|
|接触缓存刷新|1.007|
|材料表与prior准备|0.101|
|积分/健康检查|0.061|

区间和37.711ms，余量2.296ms含未包裹清零/调度/事件；不能全算硬件等待。证据compact-runtime-profile-results.json，图figures/compact-runtime-profile.png。当前增加驻留版的三次验证step读数39.79/42.12/44.05ms未作配对benchmark，不据此更新性能收益。保留全流程入口scripts/profile_runtime_worlds.py。

|id|severity|finding|evidence|suggested action|done-status|user-action|
|---|---|---|---|---|---|---|
|CP1|P1|正式动态路径相对旧版的净提速未完成验证|换序固定状态238.312μs；完整动态范围不同|保留旧基线范围，验证完整动态路径|open|用户要求判断兼容性|
|CP2|P2|动态response扫描容量，未保留紧凑按色任务列表|cap16384；每色实际约700–900|刷新时GPU生成独立world的按色任务列表，计入构造/失效成本|open|用户要求判断能否接回|
|CP3|P2|apply占显著时间|插桩7.511ms|审查主状态访存布局及融合，保留DAT完成依赖|open||
|CP4|P1|未饱和，增加驻留时引入spill|80regs，48字节local-memory；指令增加|减少临时量同时存活，进一步收益需独立验证|open|用户选择保留，停止当前探索|


清理验证：移除历史/驻留扫描参数和专用脚本、重复SAT/MILP脚本及未采用的DSATUR GPU路径；生产数值代码未变。所有256个保留Python文件语法解析通过，修改文件Ruff与diff检查通过，无已删除模块/命令的活动引用。染色证书测试通过（30点5色0解、29点120解、完整网格6色逐单元合法）；保留GPU适配器一次同状态检查最大更新差2.000888e−10m，ContactPrevious差0，ContactH差0.00048828/峰值8079.524。没有再次性能扫描或CPU物理解算。
