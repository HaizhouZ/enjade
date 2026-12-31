# Dynamic-radius fast DAT on dual-state LocalPCG

Swept candidate search serves the [dual-state PCG step](dual-state-local-pcg.md).

1. Bind the anchor and its displacement toward the trial before the first outer iteration and after each dynamics update. The retained grouped search reads these actual endpoints; local pair radii are physical margin plus endpoint motion bounds. Preserve its per-primitive AABBs, cache guard/slack and exclusions. Acceptance is owned by [dual-state DAT acceptance](dual-state-dat-acceptance.md), authorized 2026-10-04, with common-motion compatibility and checked reference normals.
2. Run geometric acceptance through the existing state transition. At frame entry Hybrid DAT and global CCD search from the anchor without advancing it. There is no independent motion-validation pipeline or extra native physical search. No new CCD/inversion guard or fallback. The old independent fixed-plane truncation is replaced by the authorized relative-motion acceptance. This preserves the historical fast DAT scope and limitations; dynamic coverage is not proof that its numerical truncation is universally collision-free.
3. Refresh physical contact geometry at accepted anchor using that same retained candidate queue and the [physical contact geometry and history](contact-storage.md); warmstart on first outer only. Bind trial before original contact preparation/LocalPCG. Force recovery and velocity commitment follow the dual-state step.
4. Alias native batch buffers directly; no world replication/repacking or old PCG executor. Contact slots and material caches remain owned by current native runtime. The DAT owner registers its mutable retained-search buffers under dual-state storage for graph capture restoration.

Refinement in `solver/hybrid_dat/dat_refine.py` owns acceptance buffers, refinement workspaces and direct propagation scheduling. SearchCache owns search buffers and alternate bounds, referencing the original native batch; no copied batch adapter is used.

For small geometry layouts ($n \le 1024$), candidate row scheduling optimizations preserve the exact input ranges, formulas, and publication boundaries: cached commit/scatter/filter, pair filtering, candidate geometry, and DAT truncation use fixed task blocks sized by candidate capacity and world count (up to ~128 blocks/batch) without changing search margins, motion bounds, cache invalidation criteria, FEM scheduling, or zero-response handling. Queue order may vary, while identity-sorted physics and deterministic replay must hold. Larger layouts retain the original schedule.

Small-layout queries may use a warp cooperatively to inspect leaf bounding boxes of the same BVH: query AABBs, leaf bounds, dirty flags, margins, and topology exclusions remain identical, eliminating serial parent-child hops while emitting the exact same leaf pairs (relying on parent bounds enclosing children and upward dirty propagation).

On SM80+ small layouts, integer queue counters targeting the same address may be aggregated within a warp (never for floating-point sums), using the active thread mask and uniform sync intrinsics; other GPUs keep standard atomics.

Small-tree BVH `grow` may execute per-world cooperatively in shared memory: leaves expand only under the original dirty/outside criteria with the same slack, and internal nodes propagate child bounds and dirty flags bottom-up by static tree level without shrinking existing bounds. Explicit block barriers are placed after load, after leaf publication, and after each level (never inside divergent per-node/dirty branches).

Dual-state acceptance starts only after candidate geometry is fully published; legacy fixed-plane truncation is no longer fused into small rigid-body geometry generation. Warp counter aggregation also applies to DAT geometry queue slot reservation while preserving exact pre-aggregation capacity and overflow checks.
