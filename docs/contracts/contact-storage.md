# Baseline contact storage

Plane 使用直接顶点状态；self contact 使用稳定 slots。当前法向、权重、physical prior、lambda/k 和身份由各 slot 唯一拥有。持续接触原位刷新；退役完成后才分配出生 slot。每轮完整刷新 AL 与 DAT 各自的集合，不用 AL 子集代替 DAT。

身份匹配按原完整身份和法向判据转移历史。子步首轮执行原缩放，其他轮不重复缩放；预测不推进持久历史。CSR 指向 slot/corner，容量不足使步骤失败，不丢弃接触。

原打包预测候选/临时接触数组仍是预测流程工作区，不是可选的旧求解路径。对外通过 `World.contact_snapshot()` 导出当前 slot/plane 状态。

图捕获保存恢复持久存储；reset/拓扑替换重建绑定并冷启动该输入的历史。详细发布顺序见 [nonlocal 流水线](nonlocal-pipeline.md)。
