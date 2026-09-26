# local优化当前状态

2026-09-26，用户选择：“保留2线程吧。足够了 删除所有废案”。

- [x] 固定2线程关联分区，direct只作生成/校验基准；移除4线程、拆小block、tile/native流水、逐程序展开及其配置入口。
- [x] 删除废案生成物/二进制/专用诊断与冗长记录，文档收敛为[当前实现](compact-static-implementation.md)和[保留证据](coop2-results.json)。
- [x] 保留单元重生成后源码/CUDA/cubin哈希一致；一次GPU同状态正确性回归通过，无重编/性能扫描/CPU物理解算。
- [x] 完整动态运行时已接入默认compact2，见full-pipeline-profile.md。
- [ ] 最终吞吐目标及旧版性能回退修复。

独立合同：[static-schedule-storage-experiment.md](../contracts/static-schedule-storage-experiment.md)。删除范围是当前compact local优化线，现有生产仿真功能及数据准备依赖保留。之前的废案不再作为待继续优化分支。

本次删除13个专用脚本、6份旧结果JSON，以及results/compact-static下571个过期产物（97,735,938字节）。原probe_compact_blocksize/probe_compact_scale分别替换为仅2线程的probe_compact_cooperative/prepare_compact_cooperative。CLI保留入口正常、已删除选项明确拒绝；Python/shell语法、Ruff、diff和代码残留引用检查通过。
