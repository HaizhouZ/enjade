# Solver and whole-step execution layout

Authorized2026-10-13: BSR + burst is the sole PCG backend. Native matrix-free action, standalone RF vector/reduction and native resident-solver alternatives are removed. The current solver interface, per-world layout and supported materials are specified in [local solve](local-only-pcg.md); current symbolic/numeric publication and cooperative solver resources are owned by [BSR + burst](resident-burst-experiment.md).

Material, current-contact, plane, inertia and joint contributions form one current-outer operator. Assembly finishes before burst; each inner action consumes that same operator. No floating-point atomic assembly, missing cross blocks, reduced budgets or stale material/geometry reuse. Shared rigid force/inverse initialization retains its original deterministic chunks; it is not a second solver. Device current-contact support and all failure guards are included in timing.

Preserve independent worlds through the existing batch scheduler. The current contiguous BSR ABI uses one world per batch; packed-world performance must not be claimed from independent-batch functional tests. Report numeric assembly, symbolic publication and cooperative solve separately, then full physical-step latency. Resource/occupancy estimates alone do not establish speed.

## Complete timestep scope (user correction, 2026-10-05)

Local-solve residency alone does not fulfill the task. The execution planner covers prediction, contact search/refresh and persistent state, CSR publication, assembly, RF/PCG, trial publication, AL update, DAT preparation/search/acceptance, anchor publication and final commit/velocity. The acceptance metric is complete timestep duration at unchanged physics and budgets.

The retained trial/anchor and contact identities remain authoritative. Fuse adjacent state transitions only after identifying their actual consumers; body poses must be ready before dependent geometry or joint consumers, and all proposal data must be ready before DAT search. A closed working set may remain in one world-owned block across multiple phases. Search/queue phases that require a wider grid remain explicit global boundaries; do not hide them outside timing or substitute unsafe block barriers. State publications that are not consumed between adjacent phases may be delayed/fused, but externally visible arrays, diagnostics and snapshots must be coherent at completion. Resource fit is necessary, not evidence of speedup.

### Resident BVH maintenance and adjacent publications

For a tree whose bounds and dirty flags fit the device shared-memory block budget, store static node IDs in bottom-up level order at planning time. A world-owned block loads bounds once, updates leaves, visits only the nodes in each level (rather than scanning every node per level), and publishes bounds/dirty flags once. An inactive cache must reset its query size but must not load/rewrite its tree. Dirty propagation, conservative growth, curved motion and query ordering remain unchanged. Eligibility follows the allocated tree footprint, independently of vertex count. Larger trees retain distributed ancestor propagation.

A world-owned transition block may join vertex and rigid-body state transitions with a barrier before consuming updated poses. Trial update plus surface publication precedes contact AL; anchor binding plus motion/curve publication precedes DAT; accepted anchor plus rigid surface publication follows DAT; commit publishes final velocities. These transitions reuse the same per-point algebra. Joint AL may follow surface publication because it reads body poses and joint state, not surface coordinates. Choose a single-block transition only when all vertex/body owners fit the device thread limit without a serial vertex loop; otherwise keep distributed owners. This is a resource rule, not a scene-name rule.

For a resource-qualified world block, outer completion shares the published trial geometry between analytic-plane AL and mesh-contact AL. Reuse the existing point/slot formulas, process all live rows in device-counted stripes, preserve episode retirement and stiffness growth, and publish plane counts once. This replaces the separate count clear, plane completion and mesh finish; it does not skip inactive retained contact tangents. Validate dense-contact throughput separately from geometric storage fit.

DAT preparation may join count/header reset, acceptance-vector initialization and plane caps in one block when the full vector owner extent fits its thread budget. A barrier must separate initializing caps from shared-body atomic minima. Larger extents retain the distributed sequence. Cached bounds and candidate discovery remain downstream of completed proposal and cap preparation.

### Capture-state storage ownership

Graph warmup/capture must preserve persistent state without allocating multiple backups of aliased world/batch views. Snapshot each underlying device storage once, including overlapping or noncontiguous views. Retain the original view bindings; restore bytes into the same allocation before capture and after capture. This changes initialization memory only, not graph contents or numerical updates. Validate alias restoration and complete trajectories, and record allocated/peak bytes separately from timestep speed.

### Statically empty mesh-contact graph

At planning time, a pure rigid topology has no admissible mesh pair when every distinct body pair is collision-filtered (including a single rigid body). This proof applies to all worlds in the batch; any soft vertex or permitted body pair retains the full mesh pipeline. It is unrelated to zero contact force or momentary separation. For a proved-empty graph, eliminate BVH/search/mesh geometry, slot matching, CSR sorting and contact-action dispatches. Preserve empty mesh headers/offsets, plane-contact capacity checks, analytic-plane AL/DAT curvature caps, rigid/joint dynamics, failure checks and accepted-anchor publication. No broadphase heuristic or reduced radius is introduced. Model/topology changes require rebuilding the simulation as before.

## World-owned contact refresh

For a world whose geometry and vertex prefix fit a block's shared-memory budget, a single block may own the complete refresh transaction: reset counts; retain previous identities; discover new response geometry from the DAT queue; deduplicate; retire and allocate slots; publish deterministic identity-ordered CSR. Geometry/force/episode rules and all capacity checks are unchanged. Barriers separate every producer from its consumers; a world never communicates with another block during this transaction. Accepted positions are loaded once into shared memory. The old identity lookup table may also reside in shared memory: initialize empty buckets, then rehash the previous live identities before any matching. This cache is bounded by the remaining block shared-memory budget, independently of global slot capacity. If the previous live count exceeds half its buckets, every lookup in that transaction uses the unchanged global table instead; the cache never drops an identity. Slot keys remain authoritative; retirement/birth occur after matching, so this lookup is immutable for the transaction. Its complete hash footprint participates in resource qualification. Degree prefix stays shared until offsets are published. Persistent slot identity, AL state, episode state, hash table and incidence ordering remain authoritative and are updated in place. Queue/slot capacity is unchanged and overflow remains an error.

Resource qualification is based on geometry and prefix storage, not scenario names. Trial binding and contact response evaluation occur after CSR publication at their existing state point. They may stay inside the same block: replace shared accepted positions with trial positions only after all anchor geometry consumers finish, publish the original trial views and evaluate each live response once from that shared trial geometry. The host refresh owner marks this response as ready for its immediately following initialization; initialization consumes and clears that marker, skipping only the otherwise identical response dispatch. A new refresh clears the marker before producing anything, and ordinary standalone initialization still computes its response. The distributed refresh is retained for worlds outside the resource fit; candidate selection requires complete W1 throughput and mixed-physics validation. This does not replace DAT search or weaken contact coverage.

### Packed-header specialization

Packed geometry headers contain immutable topology offsets and mutable candidate/contact/active-vertex counts. A compiled geometry producer may substitute only the immutable fields supplied by its existing topology owner; mutable counts remain device reads, and stores are unchanged. Qualify the exact integer-buffer ABI and constant header index before substitution. DAT's separate candidate-buffer offset must be supplied from the DAT owner, not copied from the physical-contact buffer. Changing topology recreates the compiled producer. This removes dependent address loads, not any geometric or contact work; validate full accepted trajectories and record compilation constants with profiling source identities.


### DAT queue throughput (2026-10-07 implementation authorization)
Geometry preparation stripes the complete device-counted queue over at most128 blocks across worlds (at least one per world), bounded by capacity tiles. Queue throughput does not inherit a four-block cap from geometric vertex count. All candidate predicates, relative coefficients, precision, overflow checks and acceptance boundaries remain unchanged; only atomic row reservation order may differ. Verify canonical candidate identities and accepted states, including W8. Measure complete trajectories before promotion.

Queue reservations may use the existing SM80+ warp aggregation independent of geometric vertex count: each active lane receives one unique row, grouped only by the same counter address/index. This changes queue order, not candidate multiplicity. BVH grow may stop an ancestor walk once an already-dirty ancestor absorbed all six bound updates (or no expansion is needed). The thread that first marks the ancestor dirty must continue its dirty propagation; every successful new bound extreme must continue upward. Dirty flags are Boolean0/1; use atomic max(flag,1) with its prior value. Keep atomic min/max and the kernel completion boundary; no cross-block waits or non-atomic flag races. Validate all bounds and flags against the original full ancestor walk under simultaneous overlapping updates.

The retained candidate group's integer prefix may use two kernels when more than one tile is present: independent tile-local exclusive row prefixes and inclusive nonempty-group ordinals, followed by each tile adding its preceding tile totals. A device workspace holds only two integer totals per tile/world and participates in capture/reset. Outputs, zero-group ordinals, final count and inactive-cache no-write behavior are exactly the serial integer scan's outputs; no identities or sorting keys change.

### Fixed EE traversal layout

EE queries always use two disjoint preorder subtrees per query. VF queries retain eight. These are fixed operation definitions: world count, scene size, tree size and trajectory state never select a different lane layout. Both use the same stackless traversal, candidate predicates, queue capacities and downstream canonical identity/CSR ordering. Node counts, world extent, settings and queues remain runtime data. No scene-name key, runtime autotuning, JIT, candidate omission or radius change is permitted. Verify exact candidate multisets/counts/status with an independent exhaustive oracle, and compare full W1/W8 trajectories and GPU timestep timing. Report narrow-batch latency costs even when the fixed layout improves wide-batch throughput.


### Shared-memory bank layout (2026-10-08 authorization)

Change shared-memory physical addresses only when producer and consumer ownership
and synchronization are preserved. Use fixed layout mappings shared by all scene
sizes; never specialize a kernel on vertex/world counts. Swizzles must be bijective
within allocated storage, respect vector alignment and represent every live lane.
Preserve the existing floating-point addition order, RF/PCG scalar ownership and
inactive-world masks. Inspect actual machine access width and profile shared bank
conflicts before and after; theoretical occupancy or an address model alone does
not authorize a throughput claim. Nsight Compute collection for this audit is
explicitly requested, bounded by host-memory limits and limited metrics. Nsight
Systems remains the source of complete-step timing with original concurrency.


Address-generation cost still requires measurement; zero extra capacity does not imply zero instruction cost. Do not promise conflict-free arbitrary gathers or throughput improvement without evidence. DAT relaxation and small tree grow retain shared working sets; outer completion retains resident shared geometry.


### Retained cache throughput (2026-10-12 authorization)

Existing retained-cache row producers and consumers use capacity-bounded workers across worlds without inheriting the geometric vertex-count cutoff. Retained commit may aggregate atomic reservations by equal counter address within each active warp, both for total rows and for the existing primary-group counts. Each retained record still reserves exactly one unique row and one group ordinal. Only temporary queue ordering may change; preserve the candidate multiset, conservative coverage, per-pair arithmetic, relative acceptance and all publication boundaries. No additional queue or launch is introduced.
