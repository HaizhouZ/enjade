# Baseline 状态与清理记录

## 2026-09-27

用户要求：删除 megakernel 废案和所有非 baseline 代码，清理文档及测试结果，提交当前分支。用户明确选择最近对照的 compact2 双线程 local＋slots＋nonlocal baseline，不回退到更早默认路径。此前 megakernel 实施任务取消，不再作为待完成计划。

保留材料、接触、BVH/缓存、原逐色 DAT、末色完成、模型编辑和 viser。删除替代求解/调度入口、独立实验模块、脚本、测试、设计文档和历史生成结果；场景输入 `data/` 保留。baseline 内部仍实际使用的代码生成器/源码模板保留，本次不重写它们或改动数值方程。

清单：
- [x] 唯一 baseline 仿真入口。
- [x] 删除非 baseline 路径及实验结果，重写当前文档。
- [x] 静态引用检查和 GPU 冒烟验证。
提交范围为上述清理，当前分支 `codex/tilelang-per-color`。

历史 Nsight：8×6603 顶点，dt=1/480，50 sweeps，完整 GPU 子步中位数 25.769085 ms、3009 次 kernel、310.4495 world-substeps/s。保留全部 5 个 baseline 样本在 [baseline-profile.json](baseline-profile.json)。这是既有测量，清理不重新测速；未达到吞吐目标，也未完成长程抓取保持验证。

清理前保存 7 个 baseline 生成 kernel 指纹用于核对。GPU 检查范围是一完整物理子步、capture 状态恢复、有限性/容量、根部目标与 tet 体积；不是性能基准。

验收：Ruff、Python 语法/模块引用及 Markdown 链接检查通过。`tests/check_baseline.py --expected-hashes /tmp/vertex-baseline-hashes.json` 通过：7 个生成 kernel 指纹全部保持；8×6603 顶点、50 sweeps 完整子步通过；capture 恢复检查通过，容量状态 0、有限性通过、根部误差 0、负体积 0。没有重新运行性能测试。旧 `results/` 约 1.7 GiB 已清除，只留下本次 baseline 冒烟结果（忽略目录）。
