# 正式两线程路径、历史基线与全流程计时

2026-09-26。用户要求：清理后commit，重新统计全流程timing/热点；随后要求先接入正式路径，并指出旧版已经约300μs、要求判断旧接触缓存是否可以接回两线程。

- [x] 清理当前compact废案和不再调用的assembly-stream/Newton测速入口；依赖保留、语法/Ruff/diff检查通过。
- [x] 默认compact2接入动态材料、接触刷新、逐色DAT/apply、生命周期；提交7505c80。
- [x] GPU同状态/动态/生命周期检查，结果见compact-runtime-results.json；无CPU物理解算。
- [x] 查旧日志并完成一次同批历史二进制对照。
- [x] 正式8world×6603、dt1/480、50sweeps完整流程计时及阶段图；列出下一步依据，不宣称吞吐目标达成。

## 接入与验证

compact2默认用于Simulation和两个仿真CLI，split显式保留FP32对照。材料编辑、reset、拓扑/颜色变更重建准备数据/捕获图；动态接触不使用fixture固定列表。FP16编码随每色apply更新，FP32主状态直接绑定现有world-major布局，不逐色转置。与原冻结状态测试布局有区别，不继承其性能倍率。

默认路径的异构cloth、接触消失/重生、材料修改、颜色布局替换/reset与同编码direct位置差0；tet三子步差0。真实抓布8world×6603、16次同状态逐色local的proposal最大差2.3283064e−10m。诊断曾因包装函数未暴露revision、未恢复累加式D失败；已改由batch组件检查revision并恢复共同输入后验证通过，未放宽容差。

真实抓布50sweeps连续3子步：有限、根部误差0、负体积0；相对原FP32最大位置差0.461/0.646/1.210mm，接触分支和tet体积有差异。第三步同输入world最大差compact2为1.40mm、split为0.738mm。不声称物理等价、长程稳定或抓取成功。

## 历史基线纠正

旧contact-cache-check.json：16.793600ms/50=335.872μs，包含response和摊销准备。新coop2记录341.504μs仅local；此前只拿新结构单线程576.717μs作基线，不能证明相对旧版的净提升。

现有二进制同进程六组交错，8world×6603、八色、统一response+local范围，两边都不计prepare/DAT/apply/dual/search/integration：

|版本|中位μs/轮|范围μs|采样SM频率|
|---|---:|---:|---:|
|旧接触缓存local|279.470|277.463–279.962|1890MHz|
|compact2|292.451|291.738–293.089|1890MHz|

新版本慢4.645%；六组均慢。保留现有不同精度编码，非物理等价结论。源码/cubin哈希、样本在compact-history-paired.json；复现`bash scripts/check_compact_static.sh uniform-coop --coop-historical`，无新编译。

旧接触响应公式、ContactData预计算、ContactPrevious差量和顶点六项ContactH都已经在新两线程路径使用。两个worker独占奇偶关联项，owner只加一次旧H。上表两边使用同一个旧response和紧凑按色ContactJobs，所以4.645%差异来自local实现/调度，不是丢失接触缓存；材料表示、任务分组、两个branch与同步均不同，尚未逐一归因。

正式动态接入则把按色ContactJobs改为扫描cap并用ColorMask筛选：cap16384，本状态每色实际接触约700–900。该任务列表机制可以接回：刷新时GPU生成每world独立、按色去重的列表/计数，response只处理真实任务。必须支持动态增删和任意高接触数，不照搬fixture固定列表。几何/CSR刷新后仍应使H差量缓存重新有效，不能用旧冻结50轮一次prepare替代动态刷新。

## 完整流程（CUDA Event，不是Nsight stall分解）

同一真实输入，原始GPU图早期中位37.945ms；后续公开step配对GPU31.304ms、主机完成31.439ms（254.46 world-substeps/s，约目标8000的3.18%）。频率/桌面状态未锁定，早晚样本不同，不能混作回退率。阶段插桩图40.007ms，以下来自最后一次插桩回放；阶段区间包含读取、算术及调度，不能解释为纯计算/纯等待。原始样本及口径见compact-runtime-profile-results.json。

|完整50sweep阶段|插桩ms|
|---|---:|
|local，含response与分支汇合|16.079|
|搜索、几何、CSR、历史匹配|9.570|
|apply，已融合Q16写回|7.511|
|逐色DAT|2.196|
|dual/历史保存/索引|1.186|
|接触缓存刷新|1.007|
|材料表与prior准备|0.101|
|积分/健康检查|0.061|

区间和37.711ms，余量2.296ms含未包裹清零/调度/事件节点等，不能全归于硬件等待。local内response2.606ms；uniform9.440ms、generic11.472ms同时执行，不能相加成local墙钟。两分支联合跨度每轮240.543μs，重叠177.705μs，local父区间每轮321.580μs包含response和插桩汇合成本。该动态计时不是旧固定状态341.5μs的配对加速结果。

图：figures/compact-runtime-profile.png；完整时间戳位于results/compact-runtime-profile-w8-timeline.json。复现：`scripts/profile_runtime_worlds.py --worlds 8 --sweeps 50 --search-reuse --local-dat --output results/compact-runtime-profile.json`（通过既有内存/超时guard运行）。

|id|severity|finding|evidence|suggested action|done-status|user-action|
|---|---|---|---|---|---|---|
|CP1|P1|新local相对旧接触缓存版有净回退|同批response+local慢4.645%|已定位两分支重叠损失；换序诊断238.312μs，正式动态路径尚未采用/验证|open|用户要求判断兼容性|
|CP2|P2|动态接触response未保留按色紧凑任务列表|扫描16384容量；response插桩2.606ms/400次|刷新时GPU生成独立world的按色任务列表，计入列表构建和失效成本|open|用户要求判断能否接回|
|CP3|P2|apply成为显著成本，布局与原独立测试不同|插桩7.511ms；Q/D/F world-major、Q16 world-contiguous|优先审查/调整apply合并访存；Q16已融合，不再加转置kernel。DAT完成前不能写正在被读取的端点|open||

后续合并依据：接触静态缓存/任务列表可与刷新阶段的接触几何或scatter结合，但CSR全局prefix的依赖仍须保留；末色apply与速度完成/健康统计有合并机会，须保持末轮dual读取完成状态的顺序。当前材料准备仅0.101ms，继续优化它不是主要收益来源。没有新增优化提速承诺；任务列表恢复不足以自动消除CP1。

用户进一步指出：同一旧local的单线程应保持约300μs，双线程应在此基础上争取约150μs。认同基线要求：当前保留旧接触缓存数学，不等于保留旧local执行路径；新结构单线程→两线程改善不能替代旧版→新版的净收益。旧单线程必须同批保留。150μs为目标，当前未达到，不通过更换基线宣称达成。随后诊断发现新单线程底座本身未变慢，不能据此认定必须重写旧版两线程。

## 回退定位（用户：查）

- [x] 同输入/同计时范围，旧单线程、新单线程、新双线程六组交错；复用二进制，不改生产算法。
- [x] 核对访问、任务填充和同步；NCU计数、Nsight Systems时间线与仅交换分支提交顺序的因果检查。
- [x] 候选捕获图从相同输入执行50轮，AllD、ContactH、ContactPrevious、Factors逐位相同；记录未验证范围。

最新六组中位数，8world×6603、八色、固定Q、response+local。各版使用同一个旧response及按色ContactJobs，采样频率2460–2475MHz；不含准备/DAT/apply/dual/搜索/积分。旧版保留原编码，新版保留已采用的FP16编码。

|版本|μs/轮|
|---|---:|
|旧接触缓存单线程|279.417|
|新单线程direct|270.909|
|新两线程，当前提交顺序|292.627|
|新两线程，仅先提交generic分支|238.312|

最后一行相对当前两线程耗时减少18.6%，相对旧版减少14.7%。前次同样六组为279.255/272.056/292.729/237.684μs。**“新单线程底座变慢”的先前判断错误**。历史576.717μs是去掉response后的另一张local-only图，不能代替真实response+local序列中的单线程基线。本次去掉response的direct为466.111μs，反而比包含response慢；时间线证实图调度/重叠不同，不能把独立阶段时间相加或相减来归因。

Nsight Systems同进程、每图10轮。两个分支处理按材料程序划分的不同顶点，颜色间依赖保留，检测到的跨色提前执行为0：

|response+local图|uniform累计μs/轮|generic累计μs/轮|两者重叠μs/轮|整轮跨度μs|
|---|---:|---:|---:|---:|
|新单线程|217.710|252.912|215.210|272.296|
|新两线程，当前顺序|139.828|188.450|50.606|293.540|

分支累计时间减少142.343μs，但重叠减少164.605μs，解释了净回退。单线程generic通常在uniform开始后0.3–0.5μs开始；两线程推迟到约9–15μs。交换提交顺序后的正常计时恢复净收益，说明提交顺序是可操作的原因；尚未对换序图重新采集时间线，不能给出其重叠量，也未确定CUDA内部的具体SM准入策略。

NCU app-range、相同response+local、每图10轮：

|版本|warp指令M/轮|L2读取MB/轮|barrier stall%|long scoreboard stall%|
|---|---:|---:|---:|---:|
|旧单线程|13.615|32.746|3.22|33.42|
|新单线程|15.944|24.532|1.12|27.71|
|新两线程|16.805|30.339|13.58|24.23|

两线程相对新单线程：指令+5.4%、L2读取+23.7%，barrier占比升高。源码中每个16顶点任务拆成两个8顶点CTA，uniform两半重复准备父任务表，增加shared部分和的存取及归并同步；总CTA从528增至1056/轮。静态syncthreads代码点uniform/generic由1/0增为3/3，不能当作动态执行次数。上述计数支持额外成本存在，不能从stall百分比推算其墙钟耗时。NCU改变频率和并发，报告内的耗时不用于正常速度排序。

旧接触缓存兼容性已由同一response、ContactPrevious增量和ContactH复用证实；当前无需再用“缓存丢失”解释该固定状态回退。正式动态路径的稀疏任务列表问题CP2仍独立存在。换序仅在诊断脚本中，生产代码未改；未验证全流程/长程动态收益，CP1和150μs目标保持未完成。

证据：compact-history-diagnosis.json（原始六组样本、同状态检查、NCU计数、Nsight摘要）。复现普通计时/数值检查：`bash scripts/check_compact_static.sh uniform-coop --coop-historical`，加载已有二进制、无JIT。NCU复现：`bash scripts/profile_compact_history.sh compact2`（也支持compact_direct、old_contact_cache、direct_local_only、coop2_local_only）。Nsight使用同入口加`--historical-profile scheduling`、cudaProfilerApi范围及`--cuda-graph-trace=node:host-only`，依次捕获direct含/不含response、coop2含/不含response四张图，原始报告在results/history-scheduling.nsys-rep。

## 饱和度与增加warp（用户：确定饱和没有；没饱和则增加warp）

- [x] 测换序版本的计算/访存吞吐、实际驻留warp、可执行warp和指令发出比例，区分硬件饱和与资源驻留限制。
- [x] 复用相同算子做独立工作量1/2/4倍对照；仅用于吞吐诊断，不作为固定8world提速。
- [x] 固定原8world，依据资源限制尝试增加同时驻留/可执行warp；保留两worker、表和原数值方程，验证GPU结果及净耗时。

结论：当前8world没有达到计算或带宽饱和，寄存器占用限制了同时驻留的warp。换序版NCU采样：SM吞吐22.36%、FMA管线活跃10.95%、L1TEX吞吐12.41%、L2吞吐5.09%、DRAM吞吐1.03%；平均occupancy26.43%，每scheduler活跃warp3.224、eligible warp0.763、issue-active40.86%。FMA活跃不是实际有效FLOP/峰值，NCU采样会改变时钟及调度，不能把这些百分比直接当成未插桩238μs图的精确占比，更不能用它们倒推速度上限。

同原TileLang数值body，仅把编译器launch-bounds最少block提示从1改为6，线程数128不变（独立实验契约compact-residency-experiment.md）。保留每vertex/world两个worker、原小表与generic先提交，不改正式路径。固定8world真实GPU输出AllD/ContactH/ContactPrevious/Factors最大差均0，无CPU求解。

|资源/计数|原两线程|驻留提示6|
|---|---:|---:|
|uniform/generic寄存器每线程|111 / 96|80 / 80|
|最大驻留warp/SM，分别运行两分支|16 / 20|24 / 24|
|每线程local-memory字节|0 / 0|40 / 48|
|实际活跃warp/scheduler（NCU）|3.221|4.075|
|eligible warp/scheduler（NCU）|0.741|0.833|
|issue-active%（NCU）|39.71|43.98|
|warp指令M/轮（NCU）|16.805|18.055|
|同批response+local中位μs|264.642|251.378|

实际活跃warp增加26.5%，eligible增加12.3%，指令增加7.4%；普通计时耗时减少5.0%。每SM有4个scheduler，对应平均约12.9→16.3个活跃warp。编译器减少寄存器时产生spill（uniform40字节store/44字节load、generic44/44，ptxas静态报告，非动态流量），不能称为无代价增加warp。寄存器硬限制确实能提高实际warp数，但新内存读写和指令抵消部分收益；没有达到硬件饱和，不能报告问题已解决。

工作量诊断，同二进制、独立分配8world组，local通过grid.y增加工作量，response按组调用并全部计时。六组交错：

|独立8world组数|总顶点数|μs/轮|百万顶点更新/s|
|---|---:|---:|---:|
|1|52824|264.642|199.605|
|2|105648|438.003|241.204|
|4|211296|962.322|219.569|

2组吞吐比1组高20.8%，支持8world仍有可利用空闲；4组吞吐回落，不能据此断言4组已饱和，因为缓存工作集和response调用数也增加，本次未为4组采集硬件计数。全部状态独立，无跨world数值共享。组数增加不是原8world的优化。

本次普通计时采样频率2100–2175MHz，前次历史对比2460–2475MHz，264.6μs不与前次238.3μs作跨批回退比较。固定8world的新候选六组均快于同组原版本；未锁频，精确百分比仍依赖运行条件。NCU报告内耗时不用来代替普通计时，不将warp stall%当墙钟分解。

保留证据：compact-saturation-results.json（普通样本、GPU输出检查、资源、原始NCU计数和报告路径）。复现：`bash scripts/build_compact_residency.sh`；`bash scripts/check_compact_static.sh uniform-coop --coop-saturation --coop-components 4`；`bash scripts/profile_compact_saturation.sh baseline1`与`resident1`。建立全局饱和度基线：`bash scripts/profile_compact_history.sh compact2_generic_first saturation`。均受既有1.5GiB/150s/保留2.5GiB保护。

|id|severity|finding|evidence|suggested action|done-status|user-action|
|---|---|---|---|---|---|---|
|CP4|P1|计算/带宽未饱和，寄存器限制驻留warp；硬压寄存器引入spill|实际warp3.221→4.075/scheduler，但指令+7.4%，普通耗时仅下降5%|减少同时存活的局部临时量，保留两worker及数值方程；先确认无spill，再测固定工作量和完整动态路径|open|用户要求未饱和则增加warp|

## 翻倍点数（用户：你看看翻倍点数）

- [x] 固定8world，6603→13206顶点/world，原版和驻留提示6都测；同批计时、频率和顶点吞吐。
- [x] 翻倍状态GPU输出对照，说明复制组件与真实连接网格扩大的区别，不将吞吐增长当成单轮延时下降。

同进程六组交错、每样本50轮、均generic先提交；GPU同状态翻倍输入的AllD/ContactH/ContactPrevious/Factors最大差均0。此次沿用已有二进制，无新编译、无CPU物理解算。

|版本|6603点/world μs/轮|13206点/world μs/轮|耗时倍率|顶点吞吐增长|
|---|---:|---:|---:|---:|
|原两线程|262.664|436.756|1.663|20.3%|
|驻留提示6|237.271|423.454|1.785|12.1%|

总顶点52824→105648；原版201.109→241.892百万顶点更新/s，驻留提示6版本222.631→249.491百万顶点更新/s。点数翻倍后驻留提示6比原版中位耗时低3.05%，单份时低9.67%；这不是跨批与此前5%结论的新归因，运行顺序、缓存和采样频率有变化。本批多数样本2310MHz，最后一组原版2160MHz，未锁频；六组原始样本保留。驻留提示6的单份样本有222–248μs波动，翻倍412–456μs，不把中位数当严格峰值或普适提速。

这说明增加独立点数仍能提高单位顶点吞吐，6603点规模没有达到当前实现的吞吐上限；单轮延时仍上升，不能声称“翻倍不增延时”，也没有测出翻倍后的硬件饱和度。原两线程与驻留提示6的每block/每SM理论资源限制均未改变，只增加可调度任务。

翻倍方式为每个world放两份不连接的原网格；颜色数、关联度及材料/接触分布保留，各组件状态独立、不新增跨组件接触，布局按组件分段、world间距仍8。此前将同样组件轴称为独立world组；对这个无跨组件作用的local计时，两种解释计算等价。这里明确不是连接布网格加密，不能推广其拓扑/缓存特征。response每色按组件调用，两份时由1次变2次；该成本已包含，local分支数量不变，grid.y从1变2。未改正式路径。

证据compact-double-vertices-results.json；复现`bash scripts/check_compact_static.sh uniform-coop --coop-saturation --coop-components 4 --double-vertices`。组件分配最多4份是复用既有准备器，计时仅1/2份，其余不访问，不把多余分配计成有效工作。

## 保留增加驻留warp（用户：就这样吧，保留增加驻留warp）

- [x] 通过TileLang官方annotate_min_blocks_per_sm(6)将已选驻留提示用于正式两线程local，并保留先提交generic的顺序；不改数值body。
- [x] 运行必要GPU数值/真实状态检查，记录生成代码与边界，不继续参数扫描。

正式CompactLocal两分支使用后端macro封装的官方CUDA.annotate_min_blocks_per_sm(6)，不patch生成CUDA或依赖fixture cubin；先提交generic，汇合/DAT/apply规则保留。真实8world×6603生成__launch_bounds__(128,6)，实际两分支均80registers、48字节local-memory、12KiB共享内存，最多6 blocks/SM。保留已披露spill成本，不宣称消除该问题。

原抓布frame109→目标110，GPU同状态16次local对同编码direct最大更新差2.3283064e−10m。随后默认compact2连续3个dt1/480、50sweep子步均有限、根部误差0、负tet0，最小体积比0.31856/0.42776/0.43423。相同输入各world最大位置差0.378/0.714/1.631mm，仍不宣称动态逐位等价或完整抓取成功。本次39.79/42.12/44.05ms为验证运行的公开step读数，不是配对性能benchmark，不据此重算提速。完整状态与实际编译资源在compact-residency-runtime-results.json。

初次检查因systemd环境没有CUDA_HOME/toolchain PATH而未找到编译target；补齐环境后通过，没有改物理或验证阈值。数值body、默认颜色和材料/接触模型未变。CP4关于spill与未饱和的后续优化仍开放，按用户要求停止当前参数探索。
