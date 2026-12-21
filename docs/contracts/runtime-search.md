# Baseline search

## DAT 候选

PCG 的实际 trial-anchor 运动由 [动态半径 DAT](dynamic-radius-dat.md) 覆盖。候选几何生成和相对运动接受共用当前 anchor 与提议。

## 力接触搜索

精确 EE 几何求有限线段上的最近点，非零短边不能因 DAT 位移阈值或接触半径而退化为端点。只有数值边长平方为零时使用点—线段或点—点极限；平行边使用有限线段的夹取解。最近点接口不接收 DAT epsilon。当前距离、rest exclusion 和运动轴候选共用该几何语义；m/cm 下距离按长度缩放，最近点权重无量纲。此修正不改变接触半径、摩擦或 DAT 的运动安全判据。

VT/EE最近点及分离向量在共同局部原点下以FP32计算，避免重建绝对坐标最近点后相减。距离与单位法线由同一分离向量生成，保留原权重顺序和法线朝向；不以人为最小间隙或任意法线补足真实零距离。共同平移（计入输入量化）、长度单位变化和保存近接触实例必须验证。2026-09-29用户授权修复并完整复测。

物理预测进行初次 BVH refit/query。每轮设备 coverage 检查标记逃出缓存覆盖的顶点，仅重查受影响的 primitive，并保留未受影响 pair；不会每 sweep 无条件重做全量 broadphase。

搜索最终缓存按 primary 分组，由SearchCache直接拥有固定容量页池。每页16行，每行16B（分离轴三分量的原始位和 secondary ID），primary 存在页元数据；身份不再借用行内位。缓存总有效行数仍受原容量 P 限制，页池最多 ceil(P/16)+G 页，容纳 G 个组的尾页碎片。所有存储在 capture 前分配并进入 snapshot/reset。

每组记录覆盖两侧全部端点的1024桶依赖位。当前脏顶点映射到相同桶；交集为空才允许跳过旧行读取，桶冲突仅增加工作。交集非空时逐 pair 使用原四端点 dirty 判定，原轴位不变。新查询命中此前 clean 组时保留该组全部旧行，再重新发布该组。未变组的页和行原位不动。强制重建清空全部组和页池；释放与分配之间保留原 prefix 两阶段的设备发布边界。容量耗尽显式失败，不截断、不保留过期 pair、不扩大半径。

当前脏顶点的1024桶位图在已有coverage发布阶段每world生成一次，后续所有
缓存工作块复用同一32字位图，不分别重读全部顶点构造相同结果。不新增launch，
保留逐pair脏判定及组依赖位的原映射；位图是每次发布覆写的scratch。

当前候选每轮遍历全部有效缓存页，按实时坐标执行原分离轴筛选，再进行精确 AL 几何、历史与 DAT reference 准备。位掩码仅加速缓存失效判断，不能跳过当前几何筛选。

初次查询、dirty grow/query、计数/前缀/scatter 之间保留跨 block 发布。缓存 slack 只影响覆盖，不限制位移；所有容量和非有限检查保留。拓扑或相关设置变动使相应缓存失效。

队列与 scratch 在 graph capture 前分配；没有动态设备分配、无限自旋或截断接触兜底。[完整阶段](dual-state-local-pcg.md)

EE query scheduling uses actual BVH preorder leaf order. VT scheduling and
unordered EE ownership follow the query-order contract below. Runtime traversal
uses the GPU-prepared eight-child view and subgroup-local stack described below.
Cartesian bounds retain their existing 24-byte layout; no bound repacking pass.

Query inputs (geometry, packed topology/material views and BVH bounds) are
read-only during each query launch; only candidate outputs and overflow counters
are writable. Bounds may change in the preceding ordered grow kernel; no
cross-launch immutability or stale-cache assumption is permitted.

2026-10-09 user-authorized ancestor-update integration: for the large-tree
schedule, each leaf has one writer which unions the swept primitive bound into
its cached bound only when it escapes coverage. Every dirty leaf marks all its
BVH8 ancestors. Ancestors receive monotone atomic extrema without consuming returned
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
No additional buffer or conversion pass is permitted. Rebuild the preparation,
contact search and Hybrid DAT search artifacts together when changing the
packed level map or search launch signatures.

QueryPlan supplies immutable primitive ordering and the EE preorder leaf-node
index. Its prepared subtree-range suffix is not consumed by wide traversal.
Each subgroup owns one query in one world; the grid has a separate world axis.
All lanes in an eight-thread subgroup participate in its masked synchronizations.
Inactive tail groups do not read geometry. One program per primitive/curved/analytic
specialization handles runtime scene and world extents. No software work queue or
additional runtime query launch. Require heterogeneous-world, tail and trajectory
checks in addition to candidate coverage.

## Query order and symmetric EE traversal

2026-10-10 user-authorized NVIDIA traversal integration: execution order follows
the actual tree's preorder leaves, including rigid/FEM mixtures. EE queries use
edge leaf order. VT queries use the first incident triangle's leaf rank, with
stable vertex-ID ties; vertices without incident triangles follow in Morton
order. This is an execution permutation, with unchanged physical identities.
Prepare the VT execution permutation once with topology, without per-outer
sorting or a new executable per scene/world count. Leaf ownership and the
matching EE permutation remain fixed with the prepared topology.

For EE, each query owns only leaves after its own leaf in preorder. Reject a child whose escape index is no later than the query leaf plus one;
the entire earlier prefix is excluded using the existing node metadata. Traverse
using the query leaf's cached conservative bound. Grow/refit must finish first,
so this bound contains the current swept edge. Publish unordered leaf-node pairs into the existing 8-byte-per-pair scratch.
The pair filter evaluates both directed predicates (current swept edge versus
the opposite cached bound, including either side's dirty eligibility). If either
qualifies, order the two primitive IDs from smaller to larger and evaluate the
pair once. This order fixes the geometry, cache owner and DAT endpoint rows.
Scratch capacity counts unordered cached-bound pairs; persistent capacity counts
retained canonical pairs. Cache invalidation includes both edges' vertices.
VT retains its directed traversal. Asymmetric cached bounds and partial dirty
updates must preserve the union of the two directed predicates.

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
Refit clears the query count before the subsequent query. Subsequent outer iterations grow
only dirty coverage using the existing small-tree shared schedule or large-tree
ancestor schedule. Queries run after bound updates complete. Physical candidate
identities, directed predicates, history, capacity checks and failure behavior
are unchanged.

No online Morton keys, sorting, radix construction, mutable query-plan copies,
or topology snapshot buffers are allocated or launched. The initialization-only
Morton ordering for isolated VT queries remains part of GPU preparation. Verify
refit and both grow schedules against independent bounds/dirty oracles, directed
query coverage on heterogeneous worlds, and the complete Franka 2fold trajectory.

## Production BVH8 and leaf 18-DOP (authorized 2026-10-26)

Retain the GPU median/preorder topology, physical leaf identities, query order,
coverage guards, directed cache, forced-refit and monotone dirty-grow semantics.
Prepare an immutable eight-child view on GPU by collapsing three binary levels.
Each eight-thread subgroup queries one primitive; siblings share its projections
and a bounded shared traversal stack. Start from the root; reject clean-clean
subtrees before geometry. No traversal-front cache or new candidate identity.

VT, EE, analytic proxies and Hybrid DAT share one BVH8 update topology.
Preparation emits all leaves, including shallow leaves, followed by internal
nodes at binary depths divisible by three in bottom-up order. Other binary
nodes retain their preorder IDs but have no current bounds. Each eight-lane
group unions child boxes. Missing slots contribute an empty box and a clear
dirty bit. Monotone leaf growth keeps the union monotone between forced refits.

Small trees fuse leaf updates and reductions in shared memory. Incremental
reductions OR child dirty bits. Large trees refit leaves in parallel, then
reduce each wide level with a launch boundary until a single block can finish
the remaining levels. Incremental updates walk only the wide ancestors of
dirty leaves. A single leaf and a grid-only search need no internal update.
Grid audits also run the full BVH8 reference. Terminal spatial searches
always reset using coordinate-box support and have no incremental binding.

Internal bounds remain Cartesian AABBs. Leaf bounds additionally cache min/max
supports on six face diagonals. Forced refit resets them; dirty leaf updates union
new swept support into stored support in the existing update launch. Unchanged
leaves retain support. These arrays participate in snapshots/reset. Internal
nodes propagate only the Cartesian bounds and dirty bits. All geometry uses
FP32 with outward error margins.

Projection includes both motion endpoints and the curvature envelope. Analytic
shape proxies project their already conservative swept Cartesian bounds. Query
projections are computed once and shared by siblings. EE unordered traversal uses
both cached leaf envelopes; the unchanged pair filter separately restores the
two directed predicates. DOP rejects only certified separated swept envelopes
with physical radius and cache slack projected conservatively. It may remove
false-positive cache admissions but must retain all physical near/swept pairs.

Keep ownership, rest exclusions, capacity failures, force/refresh gates and the
existing narrowphase unchanged. Append surviving pairs directly to existing
scratch; no additional screening list or runtime launch. GPU-only preparation
and multiworld-specific data remain correctly indexed. Changes to numerical
acceptance or the block DAT solver are outside this search optimization.

The median tree has at most 31 binary levels for signed32-bit node indices; its
collapsed depth is at most11, so an80-entry subgroup stack covers 7*11+1 pending
nodes. Explicit overflow still reports failure. Empty and singleton trees retain
all defined coverage and query semantics.

Immutable wide topology stores sibling node IDs and signed tags in two contiguous
eight-element lanes. A nonnegative tag is the primitive ID of a leaf, whose escape
index is node+1; a negative tag is -escape-1 for an internal node. GPU preparation
fills them together;
runtime query does not chase binary metadata for each child. Node IDs, visit
order and eligibility are unchanged. Leaf diagonal comparisons load each axis's
adjacent lower/upper bounds as a
vector pair; all surviving pairs still pass all six axes.
No new update/copy launch or candidate list is introduced.

分组依赖位图由主几何与对侧几何的顶点桶并集组成。已有旧页回收阶段清零位图，分配阶段对非空分组一次写入主三角片三个顶点或主边两个顶点；随后scatter仅合并对侧顶点。分配与scatter沿用原kernel顺序，分组主几何位仅由独占分组线程写入，无新阶段、无额外全局同步；空分组位图仍为零。最终位图与逐候选四顶点OR逐位一致。

依赖位图的清零融合到已有旧页回收阶段：每warp独占一个变动分组，每lane清一个32-bit字。原分配阶段的单线程32次跨步清零删除；强制commit中的重复清零也删除。原kernel顺序保证新主几何位写入前已清零，未变化分组不改写。

同一棵树上连续且每层节点数不超过单个线程块宽度的顶部层级可驻留同一块，逐层同步。叶节点和较宽的层仍独立并行，父框始终为两个子框逐轴并集。
