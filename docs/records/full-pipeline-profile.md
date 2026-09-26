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
|CP1|P1|新local相对旧接触缓存版有净回退|同批response+local慢4.645%|保留旧版基线；分离材料访问/程序分组与两worker调度的成本，不再只比较新结构direct|open|用户要求判断兼容性|
|CP2|P2|动态接触response未保留按色紧凑任务列表|扫描16384容量；response插桩2.606ms/400次|刷新时GPU生成独立world的按色任务列表，计入列表构建和失效成本|open|用户要求判断能否接回|
|CP3|P2|apply成为显著成本，布局与原独立测试不同|插桩7.511ms；Q/D/F world-major、Q16 world-contiguous|优先审查/调整apply合并访存；Q16已融合，不再加转置kernel。DAT完成前不能写正在被读取的端点|open||

后续合并依据：接触静态缓存/任务列表可与刷新阶段的接触几何或scatter结合，但CSR全局prefix的依赖仍须保留；末色apply与速度完成/健康统计有合并机会，须保持末轮dual读取完成状态的顺序。当前材料准备仅0.101ms，继续优化它不是主要收益来源。没有新增优化提速承诺；任务列表恢复不足以自动消除CP1。

用户进一步指出：同一旧local的单线程应保持约300μs，双线程应在此基础上争取约150μs。认同基线要求：当前保留旧接触缓存数学，不等于保留旧local执行路径；新结构单线程→两线程改善不能替代旧版→新版的净收益。后续应以旧小表/接触缓存local为基底，保持原材料表示/访问/调度后只改变顶点内关联工作分区，旧单线程必须同批保留。150μs为目标，当前未达到，不通过更换基线宣称达成。此处是兼容性与路线判断，尚未实现该旧版两线程候选。
