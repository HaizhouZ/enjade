# Baseline simulation

2026-09-27：按用户确认，仅保留最近 megakernel 对照中的 baseline：compact2 双线程 local、slots 接触、nonlocal 流水线。删除其他求解/调度实验入口，不回退到更早默认实现。

每个物理子步：预测和材料 prior → 初次搜索及预测 DAT → 各轮接触刷新 → 每色 local/DAT/apply → 末色顶点完成 → self dual → 最终状态检查。详细阶段由 [nonlocal 流水线](nonlocal-pipeline.md) 定义；材料及接触方程见 [runtime math](../math/runtime.md) 和 [per-color math](../math/per-color.md)。保留原非线性材料、逐色 DAT、接触力律和预算。

`Simulation` 默认使用这一条 VBD 路径；显式安装的 [local PCG](local-only-pcg.md) 和 [双状态](dual-state-local-pcg.md) 使用各自契约。模型、dt、sweeps、substeps、外力、根部目标、材料编辑、reset、拓扑替换和 viser 为应用接口。当前保留路径需要 self-contact 搜索拓扑；不以旧 oracle 作为隐式 fallback。数据与材料数值仍由各输入独立持有。

错误容量和非有限状态使子步无效；捕获图不推进持久状态。拓扑替换重建绑定及图，材料修改重建相关计划。计时仅使用 Nsight，GPU 冒烟检查不构成性能或抓取保持验证。

## 长度单位接口

Model.length_unit 显式为 m 或 cm，质量和时间始终为 kg、s。旧存档没有单位时按 m 读取；Model.to_length_unit 返回物理等价的新模型，保留拓扑和质量。位置、速度、外力、驱动目标及显式 gravity/cache_slack 参数均使用模型的一致单位；默认 gravity 和 cache_slack 由模型单位确定。同一 Simulation 使用同一单位，拓扑替换不得改变其单位。在线状态不隐式切换单位。材料、接触及几何数值阈值按量纲换算，见 [单位数学](../math/units.md)。通用及软夹爪运行入口默认转成 cm，同时转换运动目标；存档保留原始 cm 轨迹，既有诊断和展示显式转换到 m/mm/N。

## 规定运动接口

set_targets 保存规定目标，state("drive") 不提前写位置或速度。预测提议目标位移并经原生 DAT 后发布；VBD 恢复原有 flags 和固定 sweep reference 的更新语义。双状态 PCG 的 trial 使用规定目标、anchor 经动态半径 DAT 提交。两条路径均从实际提交位置进入下一子步；应分别记录目标和实际位置。初始化及 set_kinematics 是显式状态设置接口。
