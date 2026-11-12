# 文档索引

使用入口：[构建](build.md)、[发布状态](release.md)、[布料材料](material-usage.md)、
[机器人](robot-usage.md)、[MPM Lite](mpm-lite-usage.md)、[发布验收表](release-checklist.md)。

## 当前生产规范

| 范围 | 规范 | 数学参考 |
| --- | --- | --- |
| 双状态与DAT | [双状态](contracts/dual-state-local-pcg.md)、[动态半径](contracts/dynamic-radius-dat.md)、[接受](contracts/dual-state-dat-acceptance.md) | [DAT](math/dual-state-dat.md) |
| 关节块DAT | [joint-block](contracts/joint-block-dat.md) | [块传播与局部LP](math/joint-block-dat.md) |
| BSR+PCG/RF | [PCG](contracts/pcg.md)、[RF](contracts/local-pcg-residual-forwarding.md) | [RF](math/residual-forwarding-experiment.md) |
| 线搜索 | [统一入口](contracts/trial-linesearch.md)、[刚体评价](contracts/rigid-trial-linesearch.md) | 按组件规范引用的模型 |
| 接触与搜索 | [搜索](contracts/runtime-search.md)、[历史与身份](contracts/contact-storage.md)、[平面](contracts/plane-contact.md) | [接触面积](math/contact-area.md) |
| 关节物理约束 | [robot-articulation](contracts/robot-articulation.md) | [关节](math/robot-articulation.md) |
| 材料 | [膜切线](contracts/membrane-tangent.md) | [膜切线](math/membrane-tangent.md) |

单位见[单位约定](math/units.md)。
`contracts/` 只保留当前生产算法的核心流程与不变量，`math/` 定义数学；`records/` 保存实测、失败及未解决问题。

## 验证记录

当前接触默认FB、无承载力decay，AL/minmap为显式可选。FB直接保存物理力，采用bulk对角尺度，并以本轮法向预测力确定切向圆盘半径；软体、刚体及平面共享响应。[组件契约](contracts/contact-complementarity.md)与[数学定义](math/fb-physical-force.md)规定该路径。实现验证及尚未完成的物理场景验收见[生产链路记录](records/production-contact-update-plan.md)，不能把局部夹持通过视为全场景通过。

接触调查的当前入口和待办只见[测试交接](records/contact-vibration-handoff.md)与[可执行入口清单](../tests/contact/README.md)。

已删除退役实验设计。历史实测和未解决问题仍留在记录中，不能视为当前版本通过的证明。
当前整理与验证见[算法工作记录](records/robot-contact-followup.md)和[结构清理记录](records/repository-structured-inputs.md#2026-10-27-全仓深度清理)。
