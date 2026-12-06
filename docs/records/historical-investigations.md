# 历史实验与审计记录

当前 Franka 抓持配置、验收范围及复现命令见[接触实验交接](contact-vibration-handoff.md)。以下旧版本记录可从提交 `c5c41f4` 读取。

| 主题 | 该提交中的路径 |
|---|---|
| 机器人接触与性能核对 | `docs/records/robot-contact-followup.md` |
| 全仓逐文件清理验收表 | `docs/records/code-cleanup-checklist.md` |
| 2026-10-27 发布验收全项复测 | `docs/records/release-retest.md` |
| 仓库结构化内核数据 | `docs/records/repository-structured-inputs.md` |
| Franka CoACD performance experiment | `docs/records/franka-coacd-performance.md` |
| 截至 2026-11-27 的接触实验日志 | `docs/records/archive/contact-experiment-log-through-2026-11-27.md` |
| Reversible Jacobi and intermediate-state reachability | `docs/records/franka-reversible-jacobi.md` |

例如，要查询旧 Jacobi 原型的冻结帧实验：

```sh
git show c5c41f4:docs/records/franka-reversible-jacobi.md
```


退役的实验契约、对应数学推导和旧清理计划仍可从提交 `34947ff` 查看。
例如，可用以下命令查看旧实验列表及某份冻结输入的推导。

```sh
git ls-tree -r --name-only 34947ff -- docs/contracts docs/math docs/records
git show 34947ff:docs/contracts/frozen-dat-optimality-experiment.md
```

保留在工作区的调试记录包括[接触交接](contact-vibration-handoff.md)、
[Viewer 拖布失稳](viewer-688-first-outer.md)、
[刚体原语性能](rigid-primitive-performance.md)和 [NeDO 位移尺度](nedo.md)。
