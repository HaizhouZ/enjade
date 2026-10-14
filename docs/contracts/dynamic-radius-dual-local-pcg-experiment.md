# Dynamic-radius fast DAT on dual-state LocalPCG

The single retained dual-state PCG DAT path, selected by the user (2026-10-02). Retain the dual-state LocalPCG contract except for the explicitly selected DAT/search owner below. No coarse, persistent trial, material/dt/budget changes. RF is off for the initial comparison; user subsequently authorizes explicit RF selection through [local RF](local-pcg-residual-forwarding.md).

1. Bind anchor/reference and D=trial-anchor after prediction and after each complete local PCG solve. The retained grouped search reads these actual endpoints; local pair radii are physical margin plus endpoint motion bounds. Preserve its per-primitive AABBs, cache guard/slack and exclusions. Acceptance is owned by [dual-state DAT acceptance](dual-state-dat-acceptance.md), authorized 2026-10-04, with common-motion compatibility and checked reference normals.
2. Run this retained search/truncation once and publish anchor once through the existing state transition. There is no independent motion-validation pipeline or extra native physical search. No new CCD/inversion guard or fallback. The old independent fixed-plane truncation is replaced by the authorized relative-motion acceptance. This preserves the historical fast DAT scope and limitations; dynamic coverage is not proof that its numerical truncation is universally collision-free.
3. Refresh physical contact geometry at accepted anchor using that same retained candidate queue and existing physical margin/AVBD slot laws; warmstart on first outer only. Bind trial before original contact preparation/LocalPCG. AL update and velocity commitment remain unchanged.
4. Alias native batch buffers directly; no world replication/repacking or old PCG executor. Contact slots and material caches remain owned by current native runtime. The experiment registers its mutable retained-search buffers under dual-state storage for graph capture restoration.
5. Validate actual D/norm binding, fixed-anchor changing-trial coverage, retained same-candidate relative-acceptance oracle, trial/history isolation, one prediction plus one DAT per outer, contact on anchor, world failure isolation, and eager/graph replay. Nsight only for timing: paired restored original-grasp-v3 frame109, dt1/120,20x5,W1/W8,capacity262144, identical inputs except DAT owner. Report nonlinear trajectory differences without claiming equal outputs or equal grasp quality.

The active DAT owner is `src/vertex_lab/contact/dat.py`, with search in `dat_search.py` and numerical kernels in `tile_dat_*.py` in the same directory. It accepts a native runtime batch only; the retired standalone-workspace adapter is removed.

2026-10-03授权小几何布局(n<=1024)的候选行调度优化：缓存commit/scatter/filter、pair过滤、候选几何及DAT截断保留同一输入范围/原公式/发布边界，固定任务块以候选容量及world数提供足够并行度，容量内最多约128块/批。不调整搜索margin、motion范围、缓存失效判据、FEM材料调度或跳过零响应。工作队列次序可变化，身份排序后的物理计算和重复确定性必须保持。大布局保持原调度。

小几何布局的查询允许一个warp协作检查同一BVH的叶节点包围盒：查询AABB、叶bounds、dirty判定、余量及拓扑排除保持不变；遍历方式省去串行父子跳转，输出仍为原查询会接受的叶对。此等价依赖父bounds包含子bounds及dirty向上传播，须对同一冻结查询验证完整身份集合。不是增加全对接触、扩大半径或改变几何公式。大型布局保留原树遍历。

SM80+的小布局可在warp内合并同一地址的整数队列计数：每条候选仍计算，计数返回不同连续位置；不将其用于浮点求和。参与mask取当前活跃线程，同组所有线程执行同一sync intrinsic。其它GPU保留原原子指令。CUDA依据：https://docs.nvidia.com/cuda/archive/13.0.0/cuda-c-programming-guide/index.html#warp-reduce-functions 。

小几何搜索树的grow允许单world协作块在共享内存执行：叶节点仍仅在原dirty/outside判定下按同一slack扩张；内部节点按静态树深度自底向上传播子节点包围盒与dirty，保留已有包围盒不缩小。全部传播完成才发布，不改变query范围/候选/缓存有效性。大树保留原原子祖先传播。

候选geometry完整发布后才启动双状态接受；不再在小含刚体geometry生产中融合旧的独立固定平面截断。所有候选仍写入原诊断队列，保持overflow检查；新的相对接受pass需要统一的发布边界。

协作树grow使用原树静态level映射；同层节点互不为父子，叶列表无重复，所以层内读子/写父不互相覆盖。共享内存显式barrier分别放在装载后、叶发布后和每一层完成后，不允许在按节点/dirty分支内插入部分block屏障。该kernel使用已有显式同步编译策略。

同一warp计数聚合同样可用于DAT几何队列的候选编号预留。保留每条有效候选及其独立编号，capacity/overflow判定仍按聚合前应产生的完整候选数量执行；只合并同地址整数atomic-add，不减少几何/截断计算。
