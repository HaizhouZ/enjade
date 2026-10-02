# Baseline nonlocal 流水线

2026-09-28 用户授权采用按实际运动覆盖的 DAT，并要求注意性能。材料 compact2 local 与 slots 接触时点保持；碰撞过滤采用当前状态增量及独立运动覆盖，不使用固定最大位移。实现验收见记录，契约不代表已通过测试。

## 子步顺序

1. 参数准备、物理预测和预测 plane 计数；材料 prior 保持子步物理时点。
2. 初次完整搜索、预测几何与 DAT；预测 apply 发布初始位置并准备第 0 轮。
3. 每轮 coverage 发布、必要 dirty 搜索、候选筛选、精确几何/历史/DAT reference、退役、出生、关联前缀与发布。
4. 每色 local 输出本次增量 → DAT 运动覆盖准备、必要增量查询与安全截断 → apply；末色发布由顶点完成执行。预测也在位置发布前执行同一运动覆盖与截断。
5. 所有最终位置发布后执行 self dual。最后一轮发布速度、完整计数和错误状态。

## 数据所有权与发布

- 搜索 raw/canonical 两 bank 按 primary 分组，使用当前已实现的 128 行逻辑 tile 和紧凑身份标签。生成时缓存组内 rank，scatter 直接使用 offset＋rank。独立输入不共享动态数值。
- 当前 AL 精确几何、历史转移及 DAT reference 在候选任务内完成，结果直接交给各自所有者。AL 与 DAT 法向/最近点算法不同，仍分别计算。
- seen 全部完成后退役，free stack 完全发布后出生；degree 完成后 prefix。关联发布从不可变的 partial＋base 取得 CSR 起点，不读取其他任务同时改写的 offset。
- local 的 ContactH/Previous/Response 缓存保留。DAT 保留原 atomic-min 归并；apply 覆盖当前色及所有规定运动顶点。没有候选四角点数组或额外 DAT incidence。
- 每色 local → DAT → apply 由 dispatch 发布。不可用普通 block barrier 替代，也不使用 cooperative-grid megakernel。

DAT 基准为本次颜色入口 Q；非本色自由顶点增量为零；所有规定运动顶点提议为 Target-Q。apply 发布 Q+tD 与紧凑位置，再重置 factor。跨 candidate 的 factor 以 atomic-min 合并；几何或容量失败必须拒绝提交，不能漏对继续。DAT 独立缓存不推进接触 slot 历史，物理惯性目标、old_q 不随颜色重置。规定目标保持不变；实际位置按原文 §3.7 经 DAT 截断，未完成的目标在后续颜色及子步继续尝试。

截断后检查实际 FP32 FMA 发布端点；违反任何当前半空间的顶点仅取消本次增量。检查期间 factor 只允许由原结果变为零，当前位置对全部约束可行，因此无需反复投影或恢复固定长度上限。规定运动顶点接受同样截断和舍入验证，不扩大当前半空间以强容纳其完整目标。

## 末色与预测

末色顶点完成先执行本轮 apply/plane dual。有下一轮时，用最终 Q 准备 reference、D=0、coverage、H/degree/cursor/mask 和下一轮 plane 历史。末轮保留最终 D/reference，以 physical old_q 计算速度。self dual 必须等全部顶点完成后再运行；不读取已重置 reference。

预测完成执行全量 apply 并准备第 0 轮，不执行 plane dual。`prediction_phase`、`swept_prediction`、`first_solve` 和 `continue_sweep` 保持独立语义。初次历史缩放只执行一次。

## 生命周期和限制

图捕获不推进持久历史；reset、材料/设置编辑和拓扑替换按原规则重建/失效。空候选仍发布计数，容量不足或非有限结果使该步失败。VT/EE 叶队列顺序复用，按有效计数遍历有界任务，不使用无限领取循环。

计时使用 Nsight Systems；指令、流量、warp 和资源使用 Nsight Compute。单子步耗时不代表长程抓取成功或已达到吞吐目标。

源码接口：预测与求解共享候选几何计算，分别发布预测接触或稳定 slot。具名结构在 kernel 边界组织 buffer，不引入新状态或设备搬运；移除未使用的旧缓存分支。

分割平面按原文 Eq.11/12 的两侧法向接近量分配间隙；不附加固定百分比下限/上限。仅为可验证的严格半空间保留浮点误差余量，无法验证时拒绝提交。
