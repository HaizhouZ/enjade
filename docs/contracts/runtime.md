# Baseline simulation

2026-09-27：按用户确认，仅保留最近 megakernel 对照中的 baseline：compact2 双线程 local、slots 接触、nonlocal 流水线。删除其他求解/调度实验入口，不回退到更早默认实现。

每个物理子步：预测和材料 prior → 初次搜索及预测 DAT → 各轮接触刷新 → 每色 local/DAT/apply → 末色顶点完成 → self dual → 最终状态检查。详细阶段由 [nonlocal 流水线](nonlocal-pipeline.md) 定义；材料及接触方程见 [runtime math](../math/runtime.md) 和 [per-color math](../math/per-color.md)。保留原非线性材料、逐色 DAT、接触力律和预算。

`Simulation` 只有这一条路径；模型、dt、sweeps、substeps、外力、根部目标、材料编辑、reset、拓扑替换和 viser 为应用接口。当前保留路径需要 self-contact 搜索拓扑；不以旧 oracle 作为隐式 fallback。数据与材料数值仍由各输入独立持有。

错误容量和非有限状态使子步无效；捕获图不推进持久状态。拓扑替换重建绑定及图，材料修改重建相关计划。计时仅使用 Nsight，GPU 冒烟检查不构成性能或抓取保持验证。
