# Baseline search

## DAT 候选

PCG 的实际 trial-anchor 运动由 [动态半径 DAT](dynamic-radius-dual-local-pcg-experiment.md) 覆盖。候选几何生成和相对运动接受共用当前 anchor 与提议。

## 力接触搜索

精确 EE 几何求有限线段上的最近点，非零短边不能因 DAT 位移阈值或接触半径而退化为端点。只有数值边长平方为零时使用点—线段或点—点极限；平行边使用有限线段的夹取解。最近点接口不接收 DAT epsilon。当前距离、rest exclusion 和运动轴候选共用该几何语义；m/cm 下距离按长度缩放，最近点权重无量纲。此修正不改变接触半径、摩擦或 DAT 的运动安全判据。

VT/EE最近点及分离向量在共同局部原点下以FP32计算，避免重建绝对坐标最近点后相减。距离与单位法线由同一分离向量生成，保留原权重顺序和法线朝向；不以人为最小间隙或任意法线补足真实零距离。共同平移（计入输入量化）、长度单位变化和保存近接触实例必须验证。2026-09-29用户授权修复并完整复测。

物理预测进行初次 BVH refit/query。每轮设备 coverage 检查标记逃出缓存覆盖的顶点，仅重查受影响的 primitive，并保留未受影响 pair；不会每 sweep 无条件重做全量 broadphase。

搜索最终缓存按 primary 分组，由现有 GroupedCache 拥有固定容量页池。每页16行，每行16B（分离轴三分量的原始位和 secondary ID），primary 存在页元数据；身份不再借用行内位。缓存总有效行数仍受原容量 P 限制，页池最多 ceil(P/16)+G 页，容纳 G 个组的尾页碎片。所有存储在 capture 前分配并进入 snapshot/reset。

每组记录覆盖两侧全部端点的1024桶依赖位。当前脏顶点映射到相同桶；交集为空才允许跳过旧行读取，桶冲突仅增加工作。交集非空时逐 pair 使用原四端点 dirty 判定，原轴位不变。新查询命中此前 clean 组时保留该组全部旧行，再重新发布该组。未变组的页和行原位不动。强制重建清空全部组和页池；释放与分配之间保留原 prefix 两阶段的设备发布边界。容量耗尽显式失败，不截断、不保留过期 pair、不扩大半径。

当前候选每轮遍历全部有效缓存页，按实时坐标执行原分离轴筛选，再进行精确 AL 几何、历史与 DAT reference 准备。位掩码仅加速缓存失效判断，不能跳过当前几何筛选。

初次查询、dirty grow/query、计数/前缀/scatter 之间保留跨 block 发布。缓存 slack 只影响覆盖，不限制位移；所有容量和非有限检查保留。拓扑或相关设置变动使相应缓存失效。

队列与 scratch 在 graph capture 前分配；没有动态设备分配、无限自旋或截断接触兜底。[完整阶段](dual-state-local-pcg.md)

2026-10-09 scheduling: stackless traversal may load the adjacent escape/leaf
metadata together before AABB arithmetic, overlapping the next-node dependency
with the existing comparisons. Node traversal, pruning arithmetic, candidate
identities and overflow behavior must remain unchanged. No extra BVH build,
expanded query region, materialized candidate set or scene specialization.

EE query scheduling uses actual BVH preorder leaf order. VT scheduling and
unordered EE ownership follow the query-order contract below. Bounds, dirty
eligibility and persistent directed identities retain their original semantics.

Adjacent lanes query adjacent primitives within one subtree, preserving VT8/EE2
logical subdivision. Bounds remain the existing24B layout, loaded as three aligned
64-bit pairs before original scalar comparisons; no packed-node conversion or
extra global copy. This scheduling does not change candidate predicates.

Query inputs (geometry, packed topology/material views and BVH bounds) are
read-only during each query launch; only candidate outputs and overflow counters
are writable. Bounds may change in the preceding ordered grow kernel; no
cross-launch immutability or stale-cache assumption is permitted.

2026-10-09 user-authorized ancestor-update integration: for the large-tree
schedule, each leaf has one writer which unions the swept primitive bound into
its cached bound only when it escapes coverage. Every dirty leaf marks all its
ancestors. Ancestors receive monotone atomic extrema without consuming returned
values; no early termination, additional read or cross-lane propagation owner.
Leaf and parent addressing remains world-indexed, with existing
traversal-ordered leaf maps. Queries begin after completion of the update launch.
The cached bound, dirty mask and candidate set must match the original schedule;
capacity/failure behavior remains unchanged. Small trees whose complete bounds
and dirty flags fit the existing shared-memory budget use one block per world
and the immutable level schedule; larger trees use independent ancestor walks.

Large-tree extrema use sign-aware signed/unsigned integer atomics on aliases of
the original FP32 bound storage. This is IEEE bit-order selection, not numeric
quantization or a persistent transformed representation. Positive operands use
signed min/max and negative operands use reversed unsigned extrema; select by
sign bit, including signed zero. Preserve finite extrema and initial infinities.
No additional buffer or conversion pass is permitted. The historical AOT symbol
`query_grow_warp_program` remains an ABI name; its current default implementation
has independent ancestor walks, not same-node warp aggregation.

2026-10-10 query execution: resolve initial query ordering and disjoint subtree
entry/escape ranges during topology preparation. The resulting per-tree integer
QueryPlan contains each original VT surface vertex / EE preorder leaf exactly
once and VT8/EE2 subtree ranges. EE query rows additionally store one plus their
preorder leaf-node index in the second integer column. Tree topology, query
identities and subtree ranges remain immutable during simulation and may share
preparation across matching worlds.
Runtime traversal still evaluates the current bounds, dirty flags, motion,
ownership and overflow conditions. Persistent directed candidate eligibility is unchanged.

VT queries place eight independent worlds in adjacent lanes, retaining separate
world pointers/counters and guarding inactive tail worlds before any reads.
EE retains adjacent primitive lanes within a world. VT uses64 threads, EE128;
each primitive has one fixed layout with runtime grid extents. A single-world VT retains primitive-lane
ownership. This is one fixed program per primitive/curved operation, not an
executable per scene/world count. No software work queue or extra GPU launch.
Canonical contact ordering retains deterministic downstream state. Require
masked-tail and nonidentical-world pair oracles plus full trajectory comparisons.

## Query order and symmetric EE traversal

2026-10-10 user-authorized NVIDIA traversal integration: execution order follows
the actual tree's preorder leaves, including rigid/FEM mixtures. EE queries use
edge leaf order. VT queries use the first incident triangle's leaf rank, with
stable vertex-ID ties; vertices without incident triangles follow in Morton
order. This is an execution permutation, with unchanged physical identities.
Prepare the VT execution permutation once with topology, without per-outer
sorting or a new executable per scene/world count. Leaf ownership and the
matching EE permutation remain fixed with the prepared topology.

For EE, each query owns only leaves after its own leaf in preorder. Clip each
disjoint subtree interval's start to the node immediately following that leaf;
the entire earlier prefix is excluded without extra per-node rank loads. Traverse
using the query leaf's cached conservative bound. Grow/refit must finish first,
so this bound contains the current swept edge. Publish unordered leaf-node pairs into the existing 8-byte-per-pair scratch.
In the existing pair-filter kernel, two independent lanes evaluate
the original directed predicates using current swept geometry versus the other
edge's cached bound, including direction-specific dirty eligibility and rounding
padding. Publish each qualifying original directed identity exactly once.
Native tight-leaf checks remain in effect when enabled. Cached bounds may be
asymmetric; merely mirroring every reported pair is not equivalent.

The current directed candidate cache, geometry evaluation, AL identities and DAT
endpoint constraints remain unchanged. This eliminates reversed tree walks, not
one side of a physical constraint. Persistent capacity checks count original directed rows. Scratch capacity checks
count unordered cached-bound pairs; these are conservative and may include pairs
rejected in both directions. Scratch overflow still fails explicitly, never
truncates. No additional buffer or launch is introduced.
VT has no same-set symmetry and retains its directed traversal. Empty and single
leaf trees, arbitrary leaf identities, asymmetric cached bounds and dirty updates
on either side must pass an exhaustive directed candidate oracle.


Query and pair-filter artifacts publish matching leaf-pair ABI metadata. Scene
preparation rejects mixed old/new query and filter artifacts before execution.
Replacing both artifacts requires an explicit library build, never runtime JIT.
Historical paired artifact sets remain available as diagnostic references.

## GPU topology preparation

Initial BVH and query plans are prepared on device. Preserve the existing longest-center-span axis (first axis wins ties), stable median split, preorder node IDs and escape indices. Leaf/refit levels, parent maps and query rank/subtree ranges are device outputs, never downloaded for host reconstruction. Stable ties inherit the parent's primitive order. Empty trees and isolated VT Morton ties retain their defined behavior. Host allocation uses input extents and fixed-size capacity/error metadata only. This topology remains fixed during simulation. No frame-start or per-outer sorting or topology rebuilding is performed.

GPU topology preparation may fuse bounded subtree sorting and refit-map output into the existing level builder. Use fixed hardware tiles for block sorting, stable original-position ties, and disjoint segment ownership. Preorder leaves write their own primitive-order slot; internal refit rows follow the existing preorder at each depth. No persistent extra index or numerical change is introduced by initial preparation. Large segments retain device stable merge passes; small segments finish within their owning block.

## Runtime tree updates

At each forced frame-start refresh, refit swept leaf bounds in the existing
preorder tree and union internal bounds through the prepared bottom-up levels.
The final level also clears the query count. Subsequent outer iterations grow
only dirty coverage using the existing small-tree shared schedule or large-tree
ancestor schedule. Queries run after bound updates complete. Physical candidate
identities, directed predicates, history, capacity checks and failure behavior
are unchanged.

No online Morton keys, sorting, radix construction, mutable query-plan copies,
or topology snapshot buffers are allocated or launched. The initialization-only
Morton ordering for isolated VT queries remains part of GPU preparation. Verify
refit and both grow schedules against independent bounds/dirty oracles, directed
query coverage on heterogeneous worlds, and the complete Franka 2fold trajectory.
