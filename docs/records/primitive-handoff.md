# Production cleanup and primitive handoff — 2026-10-11

## BSR + burst correction — 2026-10-11

The user explicitly accepts BSR + burst and identifies it as the best performance path. Removing it in this cleanup was a mistake. Its source and replay integration have been restored and checked under `src/vertex_lab/burst` and `tests/performance/burst`; see [burst recovery](burst-recovery.md). The primitive failure below does not apply to BSR + burst.

## Requested delivery

- [x] Keep the fastest verified native triangle production path and precompiled runtime.
- [x] Remove temporary experiments, tests and documents; retain core regressions.
- [x] Explain the unfinished primitive integration and preserve reproducible evidence.
- [x] Recheck complete grasp and whole-step timing after cleanup.

The user ends the primitive implementation effort and requests a clean handoff.
This cleanup does not authorize claiming the failed primitive integration is complete.
The production collision path is the existing native triangle path. The unfinished analytic asset/API extension and independent runtime have been
removed completely; unsupported analytic inputs cannot silently activate a slower
pipeline. Reusable source is available only in the external handoff snapshot.

## State before cleanup

The full source/test/doc snapshot is outside the workspace at
`/home/harper/Documents/vertex_lab-handoff-20261011.tar.gz` (no binaries or Git history).
It contains the uncommitted work before cleanup. Do not unpack over production;
extract into a separate directory to inspect the failed implementation.

Historical Nsight graph timings on RTX 4060 Laptop: Franka 45×45, W1,
20 outer × 5 PCG, RF on, dt=1/120, frame 144, five restored-state samples:

| Version | Median whole-step time |
| --- | ---: |
| Native triangle production | 7.354228 ms |
| Independent primitive pipeline | 12.225160 ms |
| Rejected partial DAT fusion | 11.864304 ms |

These trajectories use different collision geometry; this is not a same-input
microbenchmark. The partial fusion was fully reverted before cleanup. No measured
primitive speed success exists. Historical primitive W8 full 420-frame grasp passed
(height 0.2381005287 m, finger loads 1.73847/1.79198 N), but does not satisfy performance.

## What failed and why

The primitive implementation appended a separate pipeline: shape bounds → rigid
BVH refit/query → native soft-tree query → fresh/persistent pair union → distance
and DAT coefficients; then accepted-anchor distance/manifold/canonical records
before native contact publication. Candidate threads were parallel, but these were
additional serial launch stages. Whole-step regression was real. GJK/manifold work
also mattered; launch ordering alone was not proven to explain the entire gap.

Original AL slots and DAT acceptance were shared late in development, but candidate
ownership, query/cache and refresh scheduling remained separate. Combining only DAT
consumers retained two queues plus a defer flag and violated the user's requirement.
It was rejected despite a small timing improvement. No hidden successful version
exists. The common typed candidate pipeline was never implemented.

## Requirements for a future implementation (unfinished)

1. Original candidate cache/query must accept typed primitives; only distance,
   narrowphase and Jacobian algebra may differ. No separate shape scheduling or
   private stream, manager, candidate lifecycle or publication pipeline.
2. Native GroupedCache currently has VT/EE size channels and triangle/edge keys.
   Simply reinterpreting IDs is invalid. Rigid rotation needs real coverage bounds;
   render vertices excluded from collision masks do not supply primitive dirty flags.
3. Preserve live AL history outside fresh overlaps. Deleting pair union without a
   replacement drops separated-but-live rigid/curved contact histories. The attempted
   canonical retention covered polygon/soft features only, not every rigid pair.
4. Preserve contact world-space witnesses, rigid torque/Jacobian, unit scaling,
   filtering, DAT motion completeness and overflow handling. Do not silently reduce
   manifolds to one point or substitute triangle geometry for an analytic request.
5. GJK uses up to 64 iterations, FP64 simplex predicates and three 4×3 local arrays.
   Polygon manifolds used a warp per pair and large shared intersection arrays.
   Naively inlining into native consumers can increase peak resource allocation.
6. Validate independent candidate/geometry oracles, persistence and W1/8/16 isolation,
   then the full grasp, then whole-step Nsight timing faster than triangle production.

Offline convex/primitive metadata and witness/Jacobian algebra are in the external
snapshot, together with removed source and old detailed records. They are not
shipped as a supported production API. The primitive integration failure remains OPEN.

## Production retained

AOT runtime, ordinary VBD and dual-state PCG/RF; existing material layout/preparation,
Morton/planned native queries, cache/adjacency reuse, robot joints and triangle
rigid/FEM contact are retained. No iteration/material/DAT changes are used to improve
the cleanup timing. Native binaries are installed in `src/vertex_lab/aot/artifacts`
as real files, independent of deleted experiment directories.

## Verification

Evidence lives in `results/production-validation`.

- W1 and W8 full 420-frame mesh grasp pass, including every hold frame 300–420.
- The pre-cleanup source passes the same W1 check. A temporary cleanup indentation
  error incorrectly marked native response ready; it was found by the new full
  regression, corrected, and its 6.19 ms timing was invalidated and overwritten.
- W8 Nsight before the last dead-code kernel rebuild: median 16.266302 ms, mean 16.249835 ms, same budget,
  one packed batch. This is aggregate eight-world step time.
- W1 Nsight before the last dead-code kernel rebuild: median 7.574696 ms, mean 7.5395018 ms, five samples,
  frame144,20×5 RF,dt1/120. Historical native 7.354228 ms is a separate run;
  no speed improvement is claimed from cleanup.
- W8 simulation at grids43/45 passes graph capture/steps with compiler imports=0,
  subprocesses=0. Independent contact-action/material/query/plane-DAT/joint checks
  pass, including query isolation W1/2/3/4/8/16.
- Removed temporary profiles/build/source copies released 15,228,904,056 bytes in
  the final deletion pass; demos/videos/core input data were retained.
- Native artifacts: 431 entries, real files rather than links into deleted results. Static rebuild
  selection is `configs/aot/production.json`. The user authorized committing this
  production state for handoff on 2026-10-11.

## Where to start

Read `tests/performance/README.md` for reproducible build/test commands. Production
source owners: `dual_state_local_pcg.py`, `local_residual_forwarding.py`,
`retained_dat/{owner,search_cache,grouped_cache}.py`, `contact_dedup.py`,
`contact_slots.py`, `compact_local_pcg.py`, and `prepared_material.py`.
The primitive integration requirements above remain a future redesign, not a
hidden toggle or unfinished fallback in these production owners.

The final dead-code pass removed primitive asset/API extensions and all witness
producer/consumer alternatives. The retained false ABI discriminator in three
factory signatures exists only to load the previously validated native binaries;
true is rejected. `body_chunks_0` and `contact_action_0` re-lowered unchanged;
`response_publish` rebuilt successfully in 4.79 seconds total for the three checks.

Final installed-library W1 Nsight rerun after rebuilding response publication:
median **8.031176 ms**, mean8.115579ms,p95 8.346516ms,max8.400743ms,5samples.
Use this final measurement, not the earlier7.57ms run, for this delivered library.
W8 full420-frame grasp was rerun successfully after this kernel rebuild; the
16.27ms W8 timing above was captured before it and is explicitly historical.
The core oracle pass preceded that last response rebuild; contact-action/body
kernels re-lowered unchanged. The final W8 trajectory validates the rebuilt
publication path. No broad cross-demo performance guarantee is made.

The cleanup removed237 source/test/document files relative to its starting
snapshot. Git still lists numerous changes because the retained precompilation
migration touches many production modules and deleted tracked files also count
as changes. They have not been hidden by reverting working performance changes
to reduce the change count. Offline inventory validation covers all431
installed kernels; remaining imports have no references to deleted modules.

## Production commit handoff

The production commit includes the retained source, static AOT selection, core
tests, cleanup deletions and this handoff record. It does not include generated
native binaries, profiler captures, videos, or local scene data. There is no push
or external publication in this handoff.

For a handoff on this machine, use the installed `src/vertex_lab/aot/artifacts`
library. For another checkout/device, build explicitly using the command in
`tests/performance/README.md`; the current local binaries target sm_89. Changing
the number of worlds does not require rebuilding the kernel inventory.

The abandoned-source snapshot is outside the repository at
`/home/harper/Documents/vertex_lab-handoff-20261011.tar.gz`; its
`handoff-inputs/convex-assets` directory preserves the old prepared geometry.
Keep this archive separate from the production checkout.

Local validated artifact manifest SHA-256: `8c833ee0a6c87d1c9f988fe07fac76778e9aa3af9f33496bece0e144060c686a`.
