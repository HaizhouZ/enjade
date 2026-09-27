# Baseline search

物理预测进行初次 BVH refit/query。每轮设备 coverage 检查标记逃出缓存覆盖的顶点，仅重查受影响的 primitive，并保留未受影响 pair；不会每 sweep 无条件重做全量 broadphase。

搜索最终缓存按 primary 分组，常规 pair 行 16B、超出身份范围时使用 20B。构建时 raw → canonical 发布；clean sweep 复用 canonical/header。当前候选每轮按实时坐标筛选，再进行精确 AL 几何、历史与 DAT reference 准备。

初次查询、dirty grow/query、计数/前缀/scatter 之间保留跨 block 发布。缓存 slack 只影响覆盖，不限制位移；所有容量和非有限检查保留。拓扑或相关设置变动使相应缓存失效。

队列与 scratch 在 graph capture 前分配；没有动态设备分配、无限自旋或截断接触兜底。[完整阶段](nonlocal-pipeline.md)
