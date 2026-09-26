# 清理提交与全流程性能复测

2026-09-26，用户要求清理不需要的代码文件后commit，再统计全流程timing分布，寻找热点及合并/融合机会。

- [ ] 核对依赖，删除无用实验代码，保留2线程local及生产仿真功能；静态检查后commit。
- [ ] 对当前可运行完整Simulation执行真实GPU计时，区分未插桩总耗时、分阶段/调度开销与公开step主机成本。
- [ ] 输出全流程耗时分布、热点及具备依赖依据的合并/融合建议，不修改物理规则或增加预算。

依据：contracts/runtime.md、runtime-search.md、per-color.md、static-schedule-storage-experiment.md。2线程local现已接入Simulation；此前独立local计时不得拼入完整动态总耗时。沿用原抓布输入、1/480 s、50 sweeps、8 worlds；测量不构成动态抓取成功证明。禁止CPU物理验证；首次仅做这一档，必要时针对实际失败修复诊断。

依赖清理：删除已失败且不被保留路径调用的assembly-stream三个模块、六个构建/验证/分析脚本及闲置Newton测速入口，共10文件；删除小表CLI相应开关。private_payload仍被tile_math导入，其余准备/历史校验代码仍有调用，不能按文件名误删。清理本身不修改数值流程；随后按用户授权接入compact2。

最新指令优先：先将2线程local接入正式路径，再commit和timing。现有清理暂存但尚未提交。新增清单：
- [x] 移除fixture硬编码，接入动态接触/材料prior/每色Q16写回与生命周期；使用当前主状态布局，不逐色转置全状态。
- [x] GPU同状态、逐色和生命周期验证，通过后默认compact2。
- [ ] 提交上述修改，再测正式compact2完整流程。

接入验证：默认compact2的cloth异构world、接触消失/重生、材料修改、颜色布局替换及reset与同编码direct差0；tet三子步差0。真实抓布8world×6603，16次同状态逐色local对照最大proposal差2.3283064e−10m。该检查曾因诊断包装器缺少revision属性、未恢复累加式D而失败；已分别将生命周期检查移到batch组件、恢复共同输入后验证通过，未放宽容差。

真实抓布50sweeps、dt1/480连续3子步：状态有限、根部误差0、负体积0。相对原FP32最大位置差依次0.461/0.646/1.210mm，接触分支和tet体积不同；3子步后同输入world间最大差compact2为1.40mm、split为0.738mm。保留已授权的FP16近似，不能声称物理等价或抓取成功。接入没有新增local提速：原341.5μs只是已选2线程冻结状态local，首次完整步约38–45ms；正式拆分计时待下项。原始小型证据见compact-runtime-results.json。

用户指出旧版已约300μs：查得contact-cache-check.json的16.793600ms/50=335.872μs，包含response及摊销准备；新coop2的341.504μs只含local。先前仅引用新结构direct576.717μs作基线是不完整的进展判断。补充同进程、交错、8world×6603、统一response+local范围的历史二进制对照；不重新编译旧数值kernel，不用不同批次数字计算精确回退率。
