# EnJade 文档索引

使用入口：[用户手册](sphinx/index.rst)、[构建](build.md)、[发布状态](release.md)、[布料材料](material-usage.md)、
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
`contracts/` 收录生产规范及单独标注的实验契约，`math/` 定义数学；`records/` 保存实测、失败及未解决问题。

## 接触与中央抓持

默认接触方程为 FB，也可选择 minmap。两者共享接触准入与物理力更新规则。[组件契约](contracts/contact-complementarity.md) · [数学定义](math/fb-physical-force.md)

Franka 中央预褶抓持使用最大坐标 ABD PCG 和 hybrid 毫米 DAT，通过十秒保持。64 模态低频修正把布相对手掌的净位移从 10.75–11.16 mm 降至 2.03 mm。[配置与复现命令](records/contact-vibration-handoff.md) · [测试入口](../experiments/contact/README.md)
