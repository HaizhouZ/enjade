# Baseline search

## DAT 候选

VBD 复用原生搜索产生的候选与 reference geometry，在每色及预测发布前执行原生 DAT。没有独立逐色运动搜索、FP64 几何验证或舍入后端点验证通路。PCG 的实际 trial-anchor 运动由 [动态半径 DAT](dynamic-radius-dual-local-pcg-experiment.md) 覆盖；两者不得混称为相同候选完备性保证。

## 力接触搜索

精确 EE 几何求有限线段上的最近点，非零短边不能因 DAT 位移阈值或接触半径而退化为端点。只有数值边长平方为零时使用点—线段或点—点极限；平行边使用有限线段的夹取解。最近点接口不接收 DAT epsilon。当前距离、rest exclusion 和运动轴候选共用该几何语义；m/cm 下距离按长度缩放，最近点权重无量纲。此修正不改变接触半径、摩擦或 DAT 的运动安全判据。

VT/EE最近点及分离向量在共同局部原点下以FP32计算，避免重建绝对坐标最近点后相减。距离与单位法线由同一分离向量生成，保留原权重顺序和法线朝向；不以人为最小间隙或任意法线补足真实零距离。共同平移（计入输入量化）、长度单位变化和保存近接触实例必须验证。2026-09-29用户授权修复并完整复测。

物理预测进行初次 BVH refit/query。每轮设备 coverage 检查标记逃出缓存覆盖的顶点，仅重查受影响的 primitive，并保留未受影响 pair；不会每 sweep 无条件重做全量 broadphase。

搜索最终缓存按 primary 分组，常规 pair 行 16B、超出身份范围时使用 20B。构建时 raw → canonical 发布；clean sweep 复用 canonical/header。当前候选每轮按实时坐标筛选，再进行精确 AL 几何、历史与 DAT reference 准备。

初次查询、dirty grow/query、计数/前缀/scatter 之间保留跨 block 发布。缓存 slack 只影响覆盖，不限制位移；所有容量和非有限检查保留。拓扑或相关设置变动使相应缓存失效。

队列与 scratch 在 graph capture 前分配；没有动态设备分配、无限自旋或截断接触兜底。[完整阶段](nonlocal-pipeline.md)
