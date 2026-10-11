# Cost-guided solver layout design

Status: implementation authorized by the user on 2026-10-05 ("做"). Selection rules require measurement before promotion. The user rejected small-scene-specific tuning. The mathematical cost model is in [solver-cost-model](../math/solver-cost-model.md). Numerical component contracts remain authoritative.

## Inputs and output

Consume the compiled topology/material plan, world count, free/generalized DOF counts, contact incidence distributions, DAT candidate distribution, GPU resource limits, and calibrated kernel resource/latency measurements. Output an execution plan with owner-preserving layouts, phase lifetimes, producer/consumer dependencies, reduction boundaries and a predicted cost interval. Reserved storage capacity is recorded separately from live work. Do not select a plan using scenario names or a standalone N<256-style threshold.

Separate immutable topology from per-outer state. Topology/geometry/material identifiers stay shared across identical worlds; physical Q, directions, residuals, multipliers and poses retain a world identity. Dynamic counts stay on device; selecting/packing work must not add host readbacks inside the CUDA Graph.

## Proposed execution layout

| Work | Lane/block ownership | Data lifetime and layout | Decision criterion |
|---|---|---|---|
| Material assembly/action | Ordered incidence stripes per vertex; fill the existing owner warp before expanding worker warps | Existing vertex-centric in-register action; topology records share across worlds; positions/directions may use topology patches only when reuse exceeds occupancy cost | Per-material instruction/degree distribution, useful lanes, patch reuse, registers and eligible warps |
| Contact action | Row evaluation and owner gather are distinct alternatives | Original slot/CSR identities retained; optional three-channel action staging only after force consumption | Actual reuse multiplicity vs extra launch/traffic; never choose from total particle count alone |
| Contact-heavy owner rows | Warp segments or fixed multiwarp chunks sized by degree buckets | Deterministic partial ownership and merge order; do not allocate 128 workers for every low-degree row | Degree histogram/tail, compaction/refresh cost and reuse across A actions |
| Rigid/joint action | One block per body/world for distributed actions | Action producers and body consumption are fused; initialization retains the deterministic partial arrays | Saved launch vs unified register footprint and branch/tail cost; action and initialization need separate models |
| PCG/RF vectors | Contiguous coordinate/world tiles; one owner per update | Reuse consumed action scratch; scalar products accumulate at vector consumption | Reduction domain, traffic, launch latency, floating-point summation constraints |
| World scalar reduction | Per-world independent deterministic reductions | No mixing of world sums; world lanes grouped to form coalesced transactions | Enough work to occupy GPU versus unnecessary inter-world scheduling waits |
| DAT/search | Candidate-pair or primary-feature tiles, independent of FEM center tiles | Reuse current graph-owned queues; preserve every live pair and geometric safety test | Actual D, bound/query cost, queue imbalance, cache traffic, fixed scheduling floor |

Material lanes must not inherit the contact reduction's worker count. A block can use separate warp-local owner groups for the two phases, but a full-block barrier that makes idle contact warps wait through material evaluation is a measurable cost, not free fusion. Changing the material phase to sixteen centers per W1 warp versus two centers per W8 warp is an example of lane packing, not yet a selected policy: grid-tail and reuse costs can reverse the choice.

The existing [row, coordinate, world] solver layout already makes W8 contiguous; there is no proposal to transpose all state buffers indiscriminately. Topology ordering should balance same material/corner sequence (less divergence) against neighbor reuse (less gather traffic). Report the tradeoff for both. Never duplicate immutable topology W times to obtain simpler indexing.

## Ordering and fusion boundaries

1. Anchor refresh and contact preparation publish the frozen outer inputs.
2. Material/body/joint initialization publishes RHS and diagonal inverses. RF history is read at the existing initialization boundary.
3. Each action evaluates the complete coupled operator; contact staging, if selected, must precede both soft and rigid consumers. Material action and rigid/joint producer work do not require each other's output.
4. Complete all world-local action products before its scalar solve/update. Fusing this boundary requires a valid within-block/cooperative ownership proof; no unsafe cross-block spin barriers.
5. Preserve RF projection, AL update and DAT placement and counts. DAT remains separate from the trial solve.

For multiworld execution, the model compares combined-world grids against independent subgraphs only after accounting for shared bandwidth and extra launches. Do not default to one stream/graph per world or promise removal of world-wide iteration dependencies.

## Calibration and promotion

Calibrate initialization, ordinary action, RF action, contact refresh, DAT and vector/reduction phases separately. Collect Nsight Systems complete-step/critical-path data and Nsight Compute issue, barrier, register, cache-sector and DRAM data. Nsight Compute replay duration is not the production timing baseline.

Use W1/W8 of the 121-vertex plus six-body scene and the established 6603-vertex mixed-material grasp. Sample open/no-force, loaded grasp and dense contact states. Freeze inputs for operator tests and candidate comparisons. Count *consumed* CSR rows, not only force-active rows. Validate full 408-step current setup and established grasp regression before promotion.

Retain numerical operators, all incidences, contact laws, RF/PCG budget, two-pass DAT acceptance and capacity/failure checks. Report harmless FP32 reordering explicitly and evaluate full-trajectory behavior instead of claiming it stays bitwise identical. A single successful frozen action test is not sufficient.

Deliverables still required before schedule promotion: calibrated multi-scale cost coefficients, candidate layout measurements, selection-ranking error on held-out states, W1/W8 coupled-operator tests, and complete-step timing/scene regression. No unmeasured speedup target is presented as a result.

## Body action ownership

Initialization retains the deterministic proxy chunks for its 27-channel force/diagonal assembly. Ordinary and recycled actions use one block per body/world: the body owns the contiguous CSR range of its proxy vertices, distributes all incidences in fixed thread stripes, and applies the existing first-corner rule to combine same-body slot corners exactly once. Plane proxies and joint rows are consumed within that same block. Sum six action channels in a fixed tree, add the unchanged body inertia action, then publish the body action and ordinary/RF scalar products. No BodyPartial/JointPartial round trip occurs for actions. Joint initialization and AL updates keep their existing owners and order. This changes summation order, not the operator, and requires explicit coupled operator and full-trajectory checks. All live rows remain included; zero force does not imply zero tangent.

One block per body can expose a degree tail; measure this independently from saved launches. This design adds no static scene-size cutoff or topology duplication. This body fusion does not alter soft-body numerical operators. Material scheduling is specified separately below.

If material dispatch has zero producers, it emits no fork event. If it has exactly one producer, launch it directly on the caller stream: there is no independent work to overlap, so the fork/wait/join edges are redundant. Multiple producers retain the existing parallel streams and complete join before coupled body/scalar consumers. This decision follows DAG cardinality, not scene size.

## Material incidence concurrency

Layout trials may increase the number of material workers independently from center packing and contact workers. Workers consume fixed disjoint stripes of the original incidence sequence. Their block-local partials reduce back to the original two parity owners before the existing finish; no global element/operator intermediates are introduced. Existing two-worker layouts remain exact specializations, including their warp merge. More workers may shorten the dependency chain but increase branch divergence, register/shared usage and reduction costs. Choose only after frozen-operator and measured whole-step evidence; record FP32 summation changes. This supersedes the fixed-two-worker scheduling constraint for a validated selected plan, not the on-the-fly material operator contract.

The rigid inertia tangent is frozen with each outer linearization. Its initialization publishes ten coefficients per body/world (one translational diagonal value and the 3x3 rotated inertia). All inner actions reuse these coefficients, which are recomputed on every outer and included in state snapshots. This replaces repeated quaternion/inertia transforms, not the soft material traversal or the body contact/joint operator. Storage is O(BW), independent of contact count and mesh incidence count.

## Block-resident local solve (user correction, 2026-10-05)

The user explicitly requests fitting low-work examples into one block to remove communication. The unit of residency is the **complete coupled local solve**, not one action. Existing outer contact/AL/DAT ordering and initialization supply the same frozen RHS and block inverses. One block owns one world's RF seed and all fixed-budget PCG actions/updates; directions, residual, displacement, history, image, preconditioners and world scalar reductions stay in shared memory/registers until final publication. Block barriers replace global iteration boundaries. No cross-block spin barrier is allowed.

Select eligibility from actual vector/geometry/shared footprints, material/contact/body worker requirements, device block-thread/shared-memory limits and supported static plan features. No scenario names, arbitrary particle-count cutoffs, reduced budgets, contact omission, matrix truncation or physics changes. A large world that cannot reside keeps the existing distributed solve. Batch worlds are independent resident blocks; a single world uses one block intentionally to minimize latency.

Material action reuses existing per-element macros and ordered incidence metadata; no global element Hessian or full sparse matrix is formed. Shared positions/directions provide the working set. Contacts consume every CSR entry with the original same-body first-corner rule. Plane, body inertia and joint contributions stay in the same coupled action. The material and body phases reuse the block's threads, then join before scalar reduction. RF seed and update reuse existing scalar formulas, positivity/finite diagnostics and body stopping mask. Output displacement, RF history and observable solver state are published once at the end; scratch partials are not an API.

Validation: explicit coupled action/RF reference, frozen distributed-versus-resident local solve, per-world isolation and deterministic replay, complete original scenario trajectories at unchanged budgets, and Nsight complete local/step timing. Measure the complete resident solve, not isolated action latency. Protect the 6603-vertex W1/W8 distributed path.

The resident owner may prepare and retain **frozen element geometry factors** in shared memory once per local solve: deformation/cofactor geometry and membrane tangent coefficients, or bending gradients and stiffness. This is not a globally assembled Hessian. Preparation and action use the same numerical macros as the distributed path. Every outer recomputes these factors at its current linearization; no persistence across changing geometries is allowed. Eligibility includes this storage and the device's opt-in per-block shared-memory ceiling. Measure preparation as part of the complete solve.

Within a resident block, element owners may evaluate each complete element action once and publish corner actions to shared scratch. Vertex owners gather these in their existing fixed incidence order, so there are no atomic force sums and no global element-output buffer. Elastic corner zero is recovered as the negative sum of the other corners, preserving translation nullspace; validate the FP32 reordering against the original row action. The block joins before vertex consumption and before reusing these corner outputs.

Plane contact tangents are also frozen within one local solve. A resident block may prepare their six symmetric coefficients per geometric vertex once, with the unchanged plane law, and reuse them in soft and rigid actions. These stay block-local and are refreshed at every outer. Bending action scratch stores one scalar contraction per hinge; corner gradients remain in the shared factor cache. Neither optimization changes contact activation or stiffness.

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


Material patch membership and unique-vertex storage remain unchanged. Bank layout
changes may not introduce duplicated vertex slots, additional payload reads/writes,
shared→global substitutions, additional passes, allocations, or barriers. Retain
the bijective partial-reduction XOR layout at unchanged shared capacity and access
count. Address-generation cost still requires measurement; zero extra capacity is
not a promise of zero instruction cost. Do not promise conflict-free arbitrary
gathers or throughput improvement without evidence. DAT relaxation and small tree
grow retain shared working sets; outer completion retains resident shared geometry.


Two-worker patch initialization with RF may retain producer ownership through completion:
thread=(center*2+part)*world_lanes+world. When both workers fit within one warp,
shuffle exchanges their partials, preserving part0 then part1 summation order.
Only part0 publishes each vertex; inactive vertices/worlds participate in exchange
with initialized zeros. This can remove the partial shared allocation and its
block barrier, but must retain patch staging and any true cross-warp reductions.
No new global intermediates, extra material evaluations or scene specialization.
Non-RF initialization retains its existing completion path and reduction ownership.
Inspect compiled register allocation and reject regressions in short frozen tests.
