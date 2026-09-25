# Dynamic TileLang runtime

2026-09-24 user authorizes completing the surrounding runtime in vertex_lab, retaining TileLang: time stepping, material management, collision/contact lifecycle, independent worlds and viser interaction. External Moto/Newton repositories remain reference-only; no PD/AA/block/AGIPC restoration.

- [x] Specify runtime interfaces and time/contact lifecycle before implementation.
- [x] Implement TileLang prediction, velocity update, VT/EE/plane detection, contact history and adjacency refresh around existing solver macros.
- [x] Add scene/material construction, independent-world orchestration and explicit topology replacement.
- [x] Add headless driver and viser pause/single-step/reset/interaction.
- [x] Validate analytical motion, collision geometry/history, material rest states, dynamic contact and independent worlds; report complete-step costs and exclusions.

Authority: [runtime contract](../contracts/runtime.md), [runtime math](../math/runtime.md), existing [per-color map](../math/per-color.md). Initial scope is deformable triangles/tetrahedra with bending and static planes; no new plasticity/fracture constitutive law or articulated rigid solver. Full-pair TileLang AABB screening is the initial detector, not a scalable BVH claim. Cross-platform runtime remains untested.

Implementation: `model.py` constructs/validates scene data and independent material ownership; `tile_runtime.py` implements prediction, VT/EE/plane detection, normal-compatible contact-history transfer and CSR refresh; `runtime.py` owns continuous independent worlds, grouping, graph capture and explicit topology replacement; `viewer.py` provides simulation-thread-owned commands. The original `tile_math.py`, `tile_contact.py`, `tile_sweep.py` and `tile_worlds.py` remain unchanged. Numerical dynamics/collision work is TileLang; NumPy is used for scene construction and diagnostics, Torch for storage/transfers/submission. No new CUDA helper or Warp dependency.

Validated: analytic gravity/external-force motion; prescribed targets; membrane/bending/tet rest states; VT/EE identities and geometry against independent CPU closest-point/bounded least-squares calculations; normal-compatible history retention/decay, birth/removal, CSR coverage; swept prediction candidates; overflow rejection; topology replacement preserving another world; graph/eager equivalence and multi-substep physical time; scene serialization and material ownership. Tetrahedron drop runs180 steps, positive volume throughout. Fully supported triangle contact runs60 steps with minimum separation1.873 mm for2 mm radius. Cloth runs240 steps for1 and8 worlds. These validate the runtime baseline, not all contact physics.

Viser HTTP and queued pause/step/drag/material/reset operations pass. Browser validation shows a rendered cloth, single-step time advancing to0.0042 s and continuous motion, followed by pause. The physical loop is independent of mesh publication. Reset also pauses and resets the displayed time.

Failures retained: first test run edited source during lazy JIT compilation and failed source inspection (fixed by running stable source); second CPU oracle passed float32 to SciPy's float64 bounded solver (fixed conversion); initial viewer test requested unsupported ephemeral port0 (test now requests18080). The near-edge thickness failure below was not removed or counted as passing; the independent fully-supported contact gate is a different geometry, not a relaxation of that failure.

| id | severity | finding | evidence | suggested action | done-status | user-action |
|---|---|---|---|---|---|---|
| RT1 | P1 | Contact-thickness validation remains unfinished; the severe 50-sweep near-edge failure also occurs in local Newton. | Matched h=1/240, 0.25 s: both implementations reach 33.3227 µm minimum height at step21. Corrected 10-sweep TileLang reaches1.873222 mm versus Newton1.873318 mm. See `runtime-reference-results.json`; original baseline retained in `runtime-results.json`. | Diagnose the shared 50-sweep contact/history behavior separately from the corrected integration errors; retain ground-thickness and full-grasp validation gaps. | open | |
| RT2 | P1 | Integration incorrectly deduplicated EE candidates used by DAT. | Native DAT retains both directions; only AL force rows deduplicate. Same-state regression verifies both DAT directions and unique AL rows. Directed-DAT-only ablation does not fix the severe 10-sweep error. | Restore native candidate coverage. | done | |
| RT3 | P1 | Integration reconstructed VT barycentrics/normals and changed corner summation order. | Eight native input states now match weights/normals exactly; c0 max absolute error6.985e-10 m. Restoring native feature branches, normal construction and corner order removes the severe 10-sweep discrepancy in this scene. | Preserve native VT contact representation and compare same-state geometry before dynamic tests. | done | |
| RT6 | P1 | First8-world204-frame reuse run stops at frame178 with capacity overflow. | `results/collision-reuse-grasp-eight-final/summary.json`:177 completed frames; world0 final counts1696/2510, so its final count alone cannot identify the source/world/transient peak. | Dedicated status bit identifies search storage;16× contact capacity completed204 frames/eight worlds. Preserve overflow checks. | done | |

The initial integration used full pair enumeration and linear history scans; the search follow-up below replaces both. Generic scenes retain swept prediction bounds; the imported native scene explicitly uses static prediction queries. Neither is CCD. Contact CSR scatter uses atomics; bitwise reproducibility is not guaranteed. Topology/material state is per world. Graphs contain the full fixed-capacity advance with device counts; graph construction warms kernels and restores state. Step timings include status reset/submission, device completion and health readback; trajectory saving and rendering are separate. Existing kernel-only throughput cannot be used as whole-step throughput.

Compact measured values and source hashes are in `runtime-results.json`. Raw trajectories/logs stay in ignored `results/`. This integration does not implement new plastic/fracture laws, a rigid articulated solver or the historical two-finger scene, and does not certify those scenarios.

Initial integration complete-step samples (before reference corrections):81-vertex cloth, h=1/240 s,10 sweeps,240 continuous steps, graph enabled, capacity2048/world. Excluding the separately reported first step,1 world: median0.740 ms,1,283 world-substeps/s;8 worlds: median2.307 ms/batch,3,283 world-substeps/s (2.56× aggregate throughput). All8 trajectories match the single-world trajectory exactly in this test. These are small-scene baselines, not the prior6603-vertex workload. The final cloth minimum z is0.777 mm for a2 mm ground radius, so finite-budget ground thickness error also remains visible; do not classify this as a hard nonpenetration pass. No extra damping, caps or material changes were introduced to improve these results.

Verification commands: `tests/check_runtime.py --output results/runtime-check-final-02.json`, `tests/check_runtime_interfaces.py`, `scripts/diagnose_runtime_boundary.py --output results/boundary-new.json`, and the1/8-world `scripts/simulate.py` runs recorded in compact evidence. Ruff passes on all added files; repository-wide Ruff also reports three pre-existing findings in `kernels.py`/`packing.py`, untouched. `git diff --check` passes. Core numerical source bytes match commit35126d4. The final viewer's reset was also verified in the browser (Time0.0000s, Run off); the localhost server is left paused for inspection.

2026-09-24 reference follow-up requested by user: use existing Newton and MotoSim rather than treating runtime behavior as an isolated new solver.

- [x] Establish source-level correspondence for detection, contact geometry/history and step order; keep the two references distinct.
- [x] Run the same near-edge scene with matched parameters in local Newton; compare absolute dynamic quantities before attributing the failure.
- [x] Record differences and reference-backed corrections without changing the material/contact laws or importing Moto's distinct solver pipeline.

Reference roles: local modified Newton is the behavioral reference for current per-color DAT and soft AVBD; it is not official upstream or Moto production. Newton `solver_vbd.py` defines predict/prepare/per-color/dual order, `soft_avbd.py` defines contact geometry/history, `geometry/kernels.py` defines feature branches, and `tri_mesh_collision.py` provides BVH build/refit/query. Moto `src/collision/aabb_tree.cpp` provides a spatial-tree example and `src/contact/device_active_set.cu` canonical identities and hash lookup. Moto's CCD/active-set solver lifecycle differs and is not transplanted. Both repositories remain read-only.

Two reference-backed corrections are RT2/RT3 above. No timestep, material/contact coefficient, damping, displacement cap or sweep budget was changed. The 10-sweep result improves after preserving native VT geometry/order, not after directed-DAT correction alone. The 50-sweep result remains a shared reference failure; agreement is not a physical pass or proof of its cause. Native BVH queries are static while this detector also screens predictor-swept bounds; native incidence/reduction order differs. No full-trajectory equivalence is claimed.

After correction: runtime analytical/geometry/history/overflow and 180-step tet/60-step supported-surface gates pass; graph/eager, independent material/topology ownership and viser queued-interface gates pass. The 240-step cloth run passes finite-state checks but still ends at0.7765 mm minimum z for2 mm ground radius. Its complete-step median is0.889 ms, aggregate1,108 world-substeps/s; this separate run is not an isolated performance comparison. At this checkpoint BVH/hash and original grasp integration were still outstanding; the search follow-up below supersedes that implementation status. Physical validation remains open.

Reference evidence and source hashes: [runtime-reference-results.json](runtime-reference-results.json). Reproduction commands are in README. `scripts/export_runtime_newton.py` runs only in the external Newton environment; vertex_lab runtime has no Warp dependency. The same-state gate checks native primitive identity/corner order, contact weights/normals/c0 and directed DAT coverage on eight frames. Final new/modified-file Ruff and `git diff --check` pass.

2026-09-25 user authorizes the remaining runtime work after repository status review, in this order:

- [x] Replace full-pair detection with a refittable spatial hierarchy and linear history scans with a hash index, retaining exact geometric/contact rules; validate against exhaustive/native references.
- [x] Integrate the original soft-finger/cloth geometry and recorded root motion; compare dynamic motion/contact/grasp metrics, never treat capture success as grasp success.
- [x] Measure complete dynamic multi-world throughput including detection/history/preparation and report build/refit/resource/synchronization costs separately.

Authority remains runtime contract/math and per-color math. Use mathematical-algorithm-development workflow. CPU constructs spatial tree topology only at scene creation/replacement; TileLang refits/query arithmetic and hash build/lookup run every relevant refresh. No new material law or solver budget changes.

Search implementation is now active: spatial median topology is built per world on creation/replacement; TileLang refits/query kernels preserve candidate predicates, directed EE DAT and unique AL rows. History uses a half-full-or-less hash table with complete-key comparisons and atomic-min displacement insertion. No backend-specific CAS, new thread tuning or hidden exhaustive fallback. CPU topology construction is not a per-sweep operation.

Validation:16 deformed/predictive states match the exhaustive oracle exactly for candidates, geometry and transferred history;64 colliding hash keys survive five index rebuilds. Three native grasp states contain exactly205/188/608 matching DAT candidates and identical contact weights. Normal max errors5.97e-5/6.41e-5/1.30e-4 satisfy the documented-in-test float32 position-roundoff/separation bound; the initial fixed1e-5 angular tolerance failed and is retained as a diagnostic, not called exact parity. Regenerated-contact native sweeps differ by at most29.8 nm in position and3.55 µN in dual; four batched worlds pass32 native color comparisons at14.9 nm max. Runtime analytical/contact/history/overflow,180-step tet,60-step surface, interface and eight-state native boundary gates pass. New/modified files pass Ruff; `git diff --check` passes.

Original scene integration preserves6603 vertices,4096 tets,8 native colors,material arrays,50 driven roots and all204 recorded frame targets. Native bend opposite vertices may share a color because the local stage reads a common completed position state; import validation now permits that original schedule. Driver assigns roots and zero velocity before each physical substep. Separate ground radius/friction/damping and fixed-within-substep candidate selection are explicit settings. DAT epsilon1e-5/gamma0.85 are exported, not replaced with small-scene defaults. EE detection uses native closest-point distance; contact normal retains native weighted separation. The first smoke failed on overly strict bending color validation; the next failed capacity because generic swept prediction retained71,540 candidates. Final scene uses native static queries from its source configuration, not a capacity-triggered fallback or raised capacity.

At the native100-sweep budget,204 frames complete; root error is zero. Hold frames156–204: both TileLang and recorded Newton have0/49 bilateral loaded samples. Their minimum hold cloth highest points are242.20/241.84 mm; worst tet volume ratios−1.248/−1.044; maximum cloth-finger depths0.236/0.221 mm. Reference source hashes match. These are two failed physical validations, not proof of a unique shared cause. Motion/metric plots are under `results/grasp-spatial-full/`; no intersection certificate is claimed.

Search timings on native state110: exhaustive pairs15.431 ms versus refit+query0.535 ms (28.9×); refit alone82.9 µs across31 dispatches, query454.6 µs. History initialization535.6→7.04 µs; full snapshot+index9.22 µs separately. Search/hash payload2.648 MB +0.131 MB/world; total explicit runtime payload8.905 MB/world, excluding graph/compiler caches. CPU tree construction median0.288 s on creation/replacement; full World setup1.326 s. CUDA Graph orders refit levels, queries and original color stages without CPU readback between them; public substep completion still synchronizes and reads status. No theoretical-optimum or new occupancy claim.

Complete dynamics:100 sweeps,1 world, median58.22 ms/substep (root upload/assignment outside that substep number but inside frame timing). At10 sweeps over120 evolving frames,1/2/4/8 worlds yield156.2/160.8/154.9/149.8 world-substeps/s, with median batch-substep latencies6.28/12.24/25.28/52.73 ms. No throughput scaling benefit is established. Refit/query/preparation are still submitted per world; this is a bottleneck candidate, not a quantified sole cause. Identical-input worlds can diverge up to35.9 mm over this contact-sensitive trajectory; the one-sweep native gates and state-isolation tests pass, but long-run reproducibility is not certified. Current atomic candidate/CSR ordering is not deterministic.

| id | severity | finding | evidence | suggested action | done-status | user-action |
|---|---|---|---|---|---|---|
| RT4 | P1 | Original soft-grasp physical validation fails in both implementations. |204 frames;0/49 bilateral loaded hold; negative tet volumes. Follow-up identifies boundary-induced velocity pulses; no physical fix adopted. | Diagnose physical failure separately from same-state implementation equivalence. | open | y |
| RT5 | P1 | Complete dynamic multi-world scaling remains limited; long trajectories diverge across identical worlds. |Batched preparation improves8-world throughput153→215 world-substeps/s; identical worlds still differ by35.4 mm. Native single-sweep gate passes. | Batch collision/preparation; isolate ordering sensitivity before claiming reproducible dynamics. | open | y |

Compact evidence: [runtime-search-results.json](runtime-search-results.json). Commands in README; `scripts/simulate_grasp.py --worlds N --frames 120 --sweeps 10` reproduces the throughput scope. No new damping, displacement caps, material changes or lowered budget were used to improve a matched comparison. PD/AA/block/AGIPC remain abandoned; external source repositories are unchanged.

2026-09-25 user asks why multi-world throughput stalls and whether inverted tets indicate wrong settings. Diagnostic scope only; no default/material/budget changes.

- [x] Audit exported scene arrays, solver/contact settings and root assignment timing against the local Newton reference.
- [x] Locate first inverted physical endpoint, inspect prior velocity prediction/solve stages and distinguish causes supported by evidence from speculation.
- [x] Measure full-step stage shares versus world count on matched states, with profiling overhead separated from normal latency.

Fresh native export matches every stored model/motion array and the manifest exactly; saved native experiment source hashes still match. Both drivers assign the same frame target before each of four substeps and zero root velocity. Physical settings remain h=1/480 s,100 sweeps,E=100 kPa,nu=0.45,15 g/finger. All rest tet volumes are positive. This rules out the checked import/configuration discrepancies, not an unsuitable original experiment setup.

Fresh first inverted physical endpoint is frame121/substep2,tet2843. Root displacement in that substep is zero; its J is0.9376 before/after root assignment,−0.3457 at the inertial target,−0.3457 after prediction DAT, and−1.1997 after100 sweeps. Free witness vertices have vertical velocities2.34–2.47 m/s and predicted displacements4.83–5.11 mm; minimum rest altitude is0.788 mm. In sweep1/color6, tentative J=+0.4854 becomes−0.4993 after DAT. Surface-pair DAT is not a positive-tet-volume constraint; the current polynomial stable Neo-Hookean force is finite at J=0. These observations locate the failure stages but do not establish why incoming velocity accumulated or attribute it to cloth/root driving. Recorded native and TileLang trajectories both first show frame-end inversion at121; agreement is not physical validation. No damping/cap/material/budget changes were made.

Matched-state profiling uses native frame109 incoming q/v,frame110 roots,one warm substep,then restores state before each of11 timing repeats at10 sweeps. Uninstrumented GPU graph medians for1/2/8 worlds are7.966/12.100/51.634 ms. Instrumented medians are9.984/16.373/63.895 ms (24–35% overhead); last-replay BVH refit+query sums are6.302/10.520/46.225 ms,roughly63/64/72% of instrumented duration. Each world adds341 level-refit dispatches and22 tree-query dispatches per substep;8 worlds have2728+176. Solver local/DAT/apply/dual dispatch counts remain80/81/81/10 across world counts. This confirms collision work dominates these instrumented runs and the per-world serial submissions impede batching; it does not measure occupancy, a hardware throughput ceiling, or the speedup a redesigned batched query will achieve. Profiling shares must not be reported as normal uninstrumented stage latency.

Evidence and reproduction commands: [runtime-diagnosis-results.json](runtime-diagnosis-results.json). New diagnostic scripts pass Ruff and `git diff --check`. RT4/RT5 remain open: this diagnosis neither fixes inversion nor delivers scalable/reproducible multi-world dynamics.

2026-09-25 user authorizes the proposed follow-up: batch collision/preparation across worlds and trace velocity accumulation before inversion, keeping existing laws/settings/budgets.

- [x] Batch compatible worlds through TileLang search, preparation and history; preserve independent topology/material/state and original per-color dependencies.
- [ ] Validate same-state candidate/history/solver parity, heterogeneous ownership/replacement and complete dynamic behavior; compare 1/2/4/8-world throughput at the same budget. Same-state/ownership checks and throughput comparison pass; physical grasp and long-run reproducibility remain open.
- [x] Trace pre-inversion root assignment, velocity, tet strain/energy and contact/material forces; distinguish observed stage effects from causal hypotheses. No corrective material, damping, cap or timestep change.

Authority: runtime and runtime-search contracts, runtime/per-color math and vocabulary. RT4/RT5 remain open pending their actual gates; batching alone does not certify grasp or determinism.

`RuntimeBatch` now batches integration, each tree level/query, plane detection, history/CSR, history snapshot/index and health. Each world retains separate topology/settings/state. Layout changes rebuild grouping; compatible layouts do not require equal meshes. History snapshot copies and hash clearing use one TileLang dispatch. No added thread/warp tuning, backend-specific helper or cross-platform runtime claim.8-world10-sweep tree dispatches fall from2728 refits+176 queries to341+22; numerical local/DAT/dual macros are unchanged.

Validation passes:16 batched-versus-independent identity/geometry/history checks with different primitive order/rest geometry/settings; survivor state/history exact after topology replacement; per-world overflow isolation;10-step grouped/separate graph positions exact on the small scene. Runtime analytic/contact/history/overflow,180-step tet,60-step surface, graph/eager and viewer interface gates pass. Three native grasp candidate sets remain205/188/608; regenerated sweep error≤29.8 nm and3.55 µN; four worlds using actual batched preparation pass32 native color comparisons at14.9 nm. Initial direct multidimensional snapshot lowering hit a TileLang vector-legalization error; explicit per-world buffer views resolved it without hardware layout tuning. A diagnostic return-variable typo was also corrected; final tests and changed-file Ruff/diff checks pass.

Paired continuous120-frame runs,h=1/480 s,4 substeps/frame,10 sweeps,baseline=a2443d1; frame throughput includes target construction/upload/assignment and completion, excludes diagnostic readback/rendering:

|worlds|old/new median batch substep ms|old/new world-substeps/s|throughput gain|
|---|---|---|---|
|1|6.290 /6.230|156.5 /158.1|1.01×|
|2|12.217 /10.088|162.0 /196.8|1.22×|
|4|25.263 /18.783|157.5 /211.5|1.34×|
|8|52.121 /37.092|152.8 /215.1|1.41×|

Separate matched-state GPU graph medians at8 worlds are51.372→35.728 ms. Instrumented new duration38.185 ms includes6.9% overhead: queries20.507 ms,refits4.379 ms,local solves10.712 ms. These are instrumented stage values, not a hardware saturation/roofline measurement. Scaling is still weak above4 worlds. Final identical-world divergence remains35.4 mm at8 worlds; no deterministic dynamics claim.

Full204-frame100-sweep run: median58.563 ms/substep,first frame-end inversion121,worst J=−2.237,max cloth-finger depth0.228 mm,0/49 bilateral loaded hold. Compared with the prior negative-volume run, the inverted trajectory changes; this is a failed physical gate, not an accuracy or grasp improvement. No driver/material/budget change.

Velocity trace on unmodified a2443d1: frame121/substep1 applies the whole5.789 mm frame displacement, then holds roots for three substeps. In the detailed repeat, tet energy rises0.895 J at fixed free positions (entire increase in root-incident tets); witness free vertical speeds rise to2.361/2.478/2.513 m/s. Same-input replay samples all color-entry/post-DAT states: direct contact force is zero on all four witness vertices, while tet force peaks9.045/15.464/6.121 N on the three free vertices. Replay endpoint difference4.83 µm limits exact trajectory equivalence. The pulse pattern repeats over preceding frames; large witness contact forces appear after inversion in the other trace. This identifies prescribed-position jumps/material response as the local source of high speed, not evidence that root-only driving itself must be removed or that remote contact has no influence. Smoothing/interpolating driver timing is a proposed next experiment, not implemented or claimed to fix inversion.

Compact evidence/commands: [runtime-batch-results.json](runtime-batch-results.json). Raw velocity traces and plot are under ignored `results/`. Reference checkout a2443d1 was used without modifying Moto/Newton. RT4 and long-run reproducibility/limited scaling in RT5 remain open.

2026-09-25 user defines the performance target:50 VBD sweeps per physical substep;1 world at1000 complete physical substeps/s;8 worlds at8000 aggregate world-substeps/s. Both require≤1 ms per completed batch;50 sweep stages must fit within that total together with integration/contact preparation/completion. The implied average sweep budget is strictly below20 µs after allowing for other work. This is a target, not a measured capability or permission to change numerical laws/detection coverage.

- [x] Measure current50-sweep GPU and host-completed step costs for1/8 worlds on the existing workload; record the gap against1 ms and preserve all physical settings.

Use the same scene/native-state source and runtime/per-color contracts as above. Timing diagnostics only; no production workflow or mathematical change in this measurement.

RTX4060 Laptop,6603 vertices,4096 tets,8 colors,h=1/480 s. Matched-state11-repeat medians at50 sweeps:1 world29.518 ms host-completed/29.375 ms paired GPU,33.88 substeps/s;8 worlds172.704 ms host-completed/172.464 ms paired GPU,46.32 aggregate world-substeps/s. Required speedups to the stated1 ms batch budget are29.5×/172.7×. Completion includes root assignment, status reset, graph submission/device completion and health readback; excludes restoration,target construction/upload,diagnostics/rendering. The paired measurement adds two GPU timing events, not per-stage events. This is a restored-state benchmark, not a continuous dynamic or successful-grasp measurement.

8-world instrumented total182.141 ms (6.5% above its separately measured plain graph median):query102.311 ms,refit24.138 ms,local solve43.550 ms. Each50-sweep batch has400 local,401 DAT,401 apply and50 dual dispatches even before search/preparation. Stage numbers include profiling effects; they are not hardware lower bounds. They establish that search optimization alone cannot make the current implementation meet the target. Achievability on this GPU remains unproven; no new numerical shortcut, detection-frequency change or thread tuning was adopted.

Evidence: [runtime-target-results.json](runtime-target-results.json). Reproduce with `.venv/bin/python scripts/profile_runtime_worlds.py --worlds 1 8 --sweeps 50 --output results/runtime-target-new.json`. The initial separate GPU/host samples varied; paired event timing was added to compare GPU versus host cost within the same replay. Ruff and `git diff --check` pass. RT4/RT5 remain open.

2026-09-25 user questions why3×3 updates are slow. Source/data audit:6553 active vertices per sweep,32856 enabled membrane-corner contributions,15934 tet-corner contributions and65120 bending-corner contributions,plus dynamic contacts. `update_color` includes gathering, material/contact assembly, two adjacency reductions and the final3×3 solve; its43.55 ms profile is not solve-only timing. `bending` recomputes physical-prior geometry/angle for damping on each evaluation although that geometry is fixed over the substep; membrane damping similarly recomputes prior deformation metrics. Precomputing these fixed quantities is a concrete optimization candidate, not an implemented change or measured saving. Current-state geometry generally changes between colors and cannot be frozen without changing the update. Assembly-versus-solve timing remains unmeasured; current local-stage time is not a hardware lower bound.

2026-09-25 user authorizes component measurements and elimination of fixed-data recomputation.

- [x] Measure pure 3×3 updates and individual material/contact assembly; gathering/reduction probes are diagnostic, not additive production costs.
- [x] Prepare physical-prior membrane metrics and bending angles/validity once per substep with TileLang.
- [x] Validate native colors, material/topology updates and runtime transitions; compare complete 50-sweep 1/8-world costs against `fa8f221`.

Authority: runtime/per-color contracts and unchanged numerical laws. No collision-frequency, driver, material, damping, cap or thread-layout changes. RT4/RT5 remain open.

Implementation: `tile_material_state.py` prepares three membrane Gram entries and bending angle/validity after prediction snapshots `old_q`. One batched dispatch per substep, no added host synchronization; 288608 bytes/world for the grasp layout. No current-state or contact term is cached. The uncached formulas remain AST-identical to the historical numerical reference after compile-time branch normalization.

Validation: native frames56/110/156, eight colors each, cached versus uncached force/Hessian values match exactly. Regenerated-contact native position error ≤29.8nm; four worlds × eight colors ≤14.9nm. Two-world20-substep cached/uncached motion matches exactly, including live rest-pose/material edits; NumPy prior-state geometry, collapsed-edge validity and topology replacement pass. Runtime, independent-world and viewer-interface gates pass. Full grasp/long-trajectory discrepancies RT4/RT5 are unchanged open issues.

Measurement: native frame110, one world/eight color dispatches (GPU medians): pure3×3 solve28.67µs; one-dispatch arithmetic probe6.14µs; membrane35.84µs, bending59.39µs, tet50.18µs, contact48.13µs; position-only gather/reduce57.18µs. Components are separate diagnostic kernels and cannot be added/subtracted to assign production fractions. One-dispatch solve is not a valid replacement for sequential VBD colors. Full local kernel107.39→102.14µs (4.9%); preparation7.17µs once per substep. Bending benefits, while membrane alone35.84→37.89µs does not. No thread/layout search.

Complete50-sweep paired replay (21 samples, alternating cache order, exactly restored common q/v/contact history; same packed allocation):

|Worlds|Uncached p50 / p95 / p99 ms|Cached p50 / p95 / p99 ms|Cached world-substeps/s|
|---|---|---|---|
|1|30.222 / 32.276 / 32.431|29.999 / 32.232 / 32.394|33.33|
|8|178.081 / 192.947 / 195.348|179.814 / 191.315 / 191.332|44.49|

Median within-pair savings:0.392ms/0.027ms for1/8worlds; distribution medians need not have that difference. This does not establish a useful eight-world throughput gain. Independent source-baseline runs were29.188→29.858ms and178.186→177.831ms, also showing that tiny full-runtime differences are unstable. The target remains1ms per complete batch. Instrumented preparation adds one dispatch and zero host synchronizations; approximately6.1/29.7µs for1/8worlds (includes profiler effects). Cache storage281.8KiB/world,2.20MiB/eight worlds. Tet prior data are not cached; this grasp's tet damping is zero.

Replay caveat: even repeated uncached complete runs diverge by41.9µm/65.6µm (1/8worlds), with changing final contact/candidate counts; cached-versus-uncached differences are comparable. This independently exposes the existing RT5 contact-order reproducibility issue, not bitwise complete-runtime equivalence. Component/native-color and small dynamic lifecycle gates above remain the numerical cache evidence. These benchmarks do not certify grasp success or repair RT4.

Evidence: [material-cache-results.json](material-cache-results.json). Reproduce: `scripts/profile_local_components.py`, `tests/check_material_state.py`, native/runtime/interface tests, `scripts/profile_runtime_worlds.py --sweeps 50 --worlds 1 8 --output <json>` (also with `VERTEX_LAB_SOURCE` pointing to detached `fa8f221`), and `scripts/compare_material_cache.py`. Setup/capture is excluded from timings and recorded separately; raw local data live under ignored `results/`.

2026-09-25 user prioritizes eliminating bandwidth waste, scheduling inefficiency and overhead to reach high throughput.

- [x] Audit useful versus scheduled work, memory traffic and kernel overhead on current 1/8-world runtime; use measured counters where available, not static source counts as achieved bandwidth.
- [ ] Remove identified redundant work within the original numerical map; validate candidate coverage, per-color results and complete 50-sweep costs.

Continue under runtime/search/per-color contracts. No timestep/sweep reduction, collision refresh reduction, new damping, thread/warp tuning or shared-world topology assumption. Dependencies required by the update must remain valid.

Counter evidence ([runtime-counter-results.json](runtime-counter-results.json), warmed frame110/eight worlds, Nsight Compute; no driver policy change): VT/EE DRAM utilization12.34%/5.97%, L2 hits93.22%/97.24%, average active threads7.08/6.38 per warp. The sampled local variant has104registers/thread,18.85% achieved occupancy and84.03% no-eligible scheduler cycles. These counters establish poor execution/memory-latency utilization, not a saturated DRAM bus or an additive causal split. Top-root refit launches eight blocks with one useful node/world,2.82µs instrumented;31refit dispatches still occur per refresh.

Sparse runtime prototype: existing clear/scatter rebuild complete unique DAT endpoints without new dispatches or buffers; local factor reset/apply visit the current color and other-color DAT endpoints, with dense prediction apply. Frame110 work falls52824→7163 vertex visits/sweep; apply grid78→11blocks/world. Logical Q/D/reference/factor payload2.747→0.372MB/sweep/world excludes metadata/cache-line effects and is not DRAM traffic ([work audit](runtime-work-audit.json)). DAT still schedules16384slots for188candidates in this state.

Result: five native/empty/full membership cases preserve Q/D/factors exactly through all eight colors. Dynamic membership, topology replacement, world isolation and default runtime/interface gates pass. Yet21alternating complete50-sweep pairs give dense→sparse medians29.119→29.653ms (1world; all21pairs slower) and172.381→172.553ms (8worlds; no stable gain). This candidate is therefore **not the default**. `Simulation(sparse_apply=True)` and profiler `--sparse-apply` retain it as an explicit ablation; the default omits membership rebuilding and uses dense reset/apply. Lower logical traffic alone did not improve throughput. [Results](runtime-sparse-results.json).

Reproduce with `tests/check_runtime_sparse.py`, `tests/check_runtime_search.py`, `tests/check_runtime_batch.py`, and `scripts/compare_material_cache.py --kind sparse --output <json>`. Source baseline44a35d7/profile comparison includes membership rebuilding; paired dense/sparse ablation has that common preparation in both. `profile_runtime_stage.py`/`profile_runtime_counters.sh` collect separate warmed counters; local counters precede the final compact-list factor reset and are labeled accordingly. Overhead elimination and the1ms goal remain unresolved.

- [x] Test query×world logical tiling against independent-world queries, including heterogeneous topology/state; measure query and complete50-sweep costs before considering adoption.

Query×world experiment: eight worlds use logical16queries×8worlds per tile, preserving total128tasks/tile with compiler-inferred mapping. Generated code confirms world=`threadIdx.x & 7`, query=`16*blockIdx.x + (threadIdx.x >> 3)`; these are inspected compiler outputs, not manual mapping directives. Traversal/pair-emission AST is unchanged. Eight separately deformed/permuted worlds and native frame110 have exactly matching directed candidates, contact identities, weights and normals.

This layout is also **not adopted**: native ordinary→interleaved VT392→390µs, EE1507→1571µs; complete50-sweep8world171.375→176.951ms. Measured interleaved EE active threads improve6.38→15.23/warp, but L1/TEX pipeline utilization64.21→89.14%, L2 throughput45.77→75.41%, and no-eligible scheduler cycles38.36→75.60%. This is evidence of a tradeoff between execution coherence and memory-system pressure, not proof that DRAM bandwidth is saturated. Profiled counter durations use differing clocks/cache/replay effects and are not the timing comparison. `--interleave-queries` is an explicit benchmark option; ordinary scheduling remains default.

Evidence: [query-layout-results.json](query-layout-results.json); reproduce with `scripts/check_query_layout.py [--native] --output <json>` and `scripts/profile_runtime_worlds.py --sweeps 50 --worlds 1 8 [--interleave-queries] --output <json>`. No cross-platform runtime claim. Broader overhead elimination remains open: BVH traversal intertwined with pair geometry, tiny upper-level refit dispatches, capacity-based scheduling, and repeated material gather/assembly require further dataflow changes; neither traffic reduction nor more active lanes alone established a throughput win.

2026-09-25 user redirects optimization to MotoSim's collision implementation and local DAT, questioning a full global search/DAT pass every sweep.

- [x] Read MotoSim production collision scheduling, BVH query implementation and local candidate ownership; distinguish it from Newton's planar DAT.
- [x] Audit which vertex_lab work is global discovery, contact geometry/history preparation, and per-color truncation; establish conditions for candidate reuse and local DAT without missed constraints.
- [x] Record a reference-backed implementation direction and remaining coverage questions before changing refresh semantics. This task is source/dataflow diagnosis; no blind frequency reduction or numerical-law change.

References: runtime/search/per-color contracts and math; MotoSim production stepper/collision/contact code, read-only. Earlier fixed-refresh restrictions describe prior experiments, not a reason to dismiss the user's new scheduling direction. RT4/RT5 remain open.

Source findings: MotoSim `src/collision/mesh_ccd.cu:2901` separates refit/traversal, queued narrow phase and finalization; `:3011` rechecks the retained candidate queue without BVH traversal. `src/contact/update.cu:188` and `:206` invoke recheck on portions of the previously searched feasible→trial segment; this is not evidence that arbitrary later VBD sweeps are covered. `src/collision/cuda/cute_mesh_ccd_production.py:54` refits both trees in one bottom-up kernel after an arrival-counter reset. Its acquire/release atomics and CUDA packet shuffles require a separate portability assessment, not literal transplantation. Moto's production AVBD sweep (`src/global_only/avbd/solver.cu:1108`) does not itself run Newton planar DAT. References were left unchanged.

Current vertex_lab `Simulation._advance` couples every sweep's reference reset to `RuntimeBatch.refresh`, which always runs global refit/query, contact geometry/history and CSR construction; every color then evaluates all DAT candidates. These are separate dependencies and should have separate lifetimes. Prior per-color preservation does not require global BVH discovery every sweep.

Proposed implementation direction (not adopted): retain a conservative broad-phase pair superset with spatial slack and validate its coverage on device at each required query state. Reuse it while all relevant primitive/query bounds remain within their envelopes; refresh when coverage expires or topology/collision settings change. This slack expands search only, never limits motion or changes contact thickness. Newly force-bearing pairs must still be discoverable within the superset; caching only currently accepted contacts/DAT rows is insufficient. Reevaluate existing distance/contact predicates at original sweep states and preserve reference resets/history laws. Swept prediction must check both endpoints. Measure the membership check, larger candidate set and actual rebuild frequency together; no claim that one build always covers50sweeps.

Local DAT direction: keep the original per-color transition; cache each candidate's four factor contributions and recompute rows incident to any changed input endpoint, including changes caused by previous DAT application. Retain unchanged contributions in vertex-wise minima; merely skipping rows after resetting factors is not equivalent. Reference/candidate/settings changes invalidate corresponding cached values. This local arithmetic schedule is distinct from global broad-phase reuse. It still requires implementation and exact per-color verification, including contact birth/removal and endpoint invalidation.

Diagnostic `.venv/bin/python scripts/audit_local_dat.py` executes original TileLang local/DAT/apply on native single-sweep inputs and compares consecutive DAT input displacements exactly. Frames56/110/156 require777/740/2379 changed-input row evaluations versus1640/1504/4864 full evaluations (first color conservatively initializes every row). About51–53% have unchanged inputs. Frame110/color1 has6 changed rows outside the current local-update incidence; frame156/color4 has38, due to prior DAT application. Thus color-only selection is insufficient. Counts are an opportunity estimate, not a scheduler parity test, speedup or complete dynamic result. Host diagnostic readbacks are untimed. Compact evidence: [local-dat-audit.json](local-dat-audit.json). Ruff and diff checks pass. Production scheduling is unchanged; candidate-reuse/local-DAT implementation and RT4/RT5 remain open.

2026-09-25 user authorizes implementing candidate reuse and local DAT to eliminate redundant collision overhead.

- [x] Implement device-validated conservative candidate reuse with the original per-sweep predicates/reference/history and per-color DAT.
- [x] Implement and measure exact DAT contribution reuse, including changes caused by earlier truncation. Rejected after overhead measurements; retain reference-geometry preparation only.
- [x] Verify same-state geometry/history/per-color equivalence, invalidation/new contacts/overflow/independent worlds and dynamic cases. Dynamic execution completes; physical grasp validation still fails (RT4).
- [x] Measure complete50-sweep1/8-world latency and reuse/rebuild costs; retain validated useful paths. RT4/RT5 remain open; eliminating all overhead and reaching1ms remain unfinished.

Checkpoint b83974f evidence: broad-phase cache validity is per world, with prediction invalidation, coordinate slack, settings checks and growing ancestor bounds on coverage expiry. Conservative projected-interval rejection removes impossible pairs before original current geometry; rest exclusion is reused within that interval. DAT now prepares only reference-dependent geometry, preserving each color's displacement-dependent plane/hit/factor computations and all endpoint contributions. It streams the actual candidate count through four logical tiles per world without thread/warp layout hints. Original DAT source remains unchanged as oracle.

Rejected prototypes:1mm AABB-only cache retained about106k rows/world and took15.93/73.90ms per1/8-world50-sweep batch. Reducing slack to0.1mm triggered about18 rebuilds/substep and regressed8-world latency to143.38ms; not adopted. Projected-interval screening reduced the sampled cache to31,564 rows and eight-world cached narrow-phase instrumentation from13.47ms to3.38ms. Endpoint-factor caching was exact on native colors but added input-comparison/storage overhead; removed in favor of reference-geometry preparation. Neither standalone stage differences nor these separate runs establish additive causal fractions.

A robustness test injecting an unusable optional separating direction initially suppressed valid pairs: a negated comparison was insufficient after compilation. Explicitly converting nonfinite direction components to zero makes the culling direction nonrestrictive and retains original pair evaluation; the dedicated regression checks contact birth under this condition. This sanitizes culling metadata only, not physical positions, normals or forces.

Eight-world long-run follow-up exposed a new cache-capacity limit: the first run stopped after177 frames; a second run with a dedicated overflow bit stopped after173. World2 had search-overflow status5 but final original DAT/contact counts2772/2967, with49 cache rebuilds in that substep. The131072-pair cache, rather than the original16384 contact capacity, was exceeded transiently. Default search capacity is increased from8× to16× contact capacity, with a separate `cache_capacity` override/error; no motion, predicate or physical capacity changes. Per-world coverage expiry still invalidates the whole world's cache; local dirty-feature discovery remains an unresolved optimization, especially after the existing inverted/deforming trajectories diverge.

The16× cache completes204 frames/eight worlds (`collision-reuse-grasp-eight-cap16`); RT6 storage failure is resolved for this regression, not a proof of unbounded capacity. Checkpoint search storage was6,611,460bytes/world plus655,360bytes DAT geometry. Physical failure/reproducibility RT4/RT5 remain open. Paired prototype medians at50sweeps were33.172→11.550ms (1world) and195.339→60.857ms (8worlds); actual sampled search builds51→1 and refit dispatches1581→31. Search dispatches1683→386, including still-launched guards/no-op discovery/growth. These are not zero-overhead or1ms results.

Continuation targets the observed49-rebuild substep: replace whole-world invalidation with dirty endpoint anchors, retain unaffected pair rows, and restrict discovery to pairs with a dirty feature. Exact original predicates remain the oracle. Checkpoint `b83974f` preserves the validated whole-world implementation for regression/performance comparison. No displacement cap, extra damping or altered contact frequency.

Local continuation result: per-vertex anchors now preserve unaffected candidates. Discovery uses mixed-time anchors (not current positions), so each cached proof retains the same coordinate-slack bound even when unchanged vertices drift in opposite directions. Dirty queries traverse all targets; clean queries traverse only dirty target subtrees. Pair retention and rediscovery are disjoint. This removes whole-world rebuilding due to a single escaped vertex without changing current contact predicates or per-color DAT.

All five correctness/runtime/interface/native gates pass. The additional30-update test forces exactly one dirty vertex each time while all others drift independently around retained anchors: exact candidate identities/geometry/history, no duplicate pairs,14–46 of174 tree nodes marked. Native all-color DAT factors/displacements/positions match exactly; regenerated-contact native positions agree within29.8nm. Independent worlds/settings/topology replacement and overflow checks pass.

Matched-state complete50-sweep timings (15 alternating pairs, h=1/480; includes root assignment/status/submission/completion, excludes restore/render):

|Comparison|1 world p50 ms|8 worlds p50 ms|
|---|---|---|
|Original global search/DAT → final local reuse, frame110|33.139 →11.751|199.993 →62.618|
|Whole-world cache → local cache, frame110|11.817 →11.977|60.709 →60.726|
|Whole-world cache → local cache, frame174|52.605 →25.490|234.752 →92.399|

Final p95/p99:11.974/12.007ms (1world),64.446/64.600ms (8worlds). Stable-state local invalidation has a small overhead (median paired savings−0.264/−0.256ms); its benefit is avoiding expensive full rediscovery under local motion. Frame174 already contains the unresolved physical failure and is a stress state, not a successful grasp. Repeated baseline endpoints vary by5.43/7.36mm there; cross-variant differences4.25/6.40mm are not a bitwise trajectory-equivalence certificate. Same-state candidate/geometry and per-color tests provide the cache correctness evidence.

Both final204-frame runs complete with checked262144-pair capacity. Full evolving median substep12.422/62.295ms; aggregate world-substeps/s including target updates56.49/103.64. World0 first frame-end inversion123/122, worst volume ratio−1.205/−1.143, bilateral loaded hold0/49 for both. Eight identical-input worlds diverge up to0.231m. These remain failed physical/reproducibility validations (RT4/RT5), not defects hidden by performance measurements. Continuous paths differ through existing atomic ordering; no claim of dynamic speedup from comparing different resulting trajectories.

The final search cache costs13,170,032bytes/world; prepared DAT655,360bytes/world:13.18MiB/world or105.48MiB/eight worlds additional to original runtime storage. Retaining clean rows requires two candidate/axis banks; this is6.25MiB/world more than the whole-world checkpoint. Topology/rest replacement recreates them. No new CPU synchronization. Search dispatches1683→386 and refit1581→31 per50-sweep batch;102query/100grow dispatches still launch under device guards. Per-color DAT remains401dispatches including prediction.

Instrumentation confirms the remaining bottleneck: frame110/eight worlds, local assembly/solve41.60ms versus discovery3.43ms, cached narrow phase3.18ms, DAT3.32ms (instrumented graph67.58ms versus separately measured complete60.36ms; not additive production-cost estimates). At frame174, dirty-pair retention5.85ms, growth6.43ms and discovery17.58ms remain substantial. Further overhead elimination must address those measured scans/dispatches and local assembly; search reuse alone cannot reach1ms. Overall overhead-elimination work remains open.

Compact evidence and reproduction: [local-search-results.json](local-search-results.json). Checkpoint measurements remain in [collision-reuse-results.json](collision-reuse-results.json); they describe b83974f, not the final local cache. Source/reference repositories outside vertex_lab remain unchanged. Ruff and diff checks pass.

2026-09-25 user requests kernel fusion, removal of ineffective work/waits and improved utilization, reaching the original throughput target. Continue from ad03e18; no changes to physical laws, per-color DAT or budgets.

- [x] Reduce the measured local assembly bottleneck through TileLang work decomposition and useful fusion; measure resource effects rather than assuming fewer launches is faster.
- [x] Remove redundant runtime staging/communication with valid producer-consumer dependencies.
- [x] Validate native per-color states, dynamic lifecycle and independent worlds; compare matched complete50-sweep1/8-world latency, then evolving trajectories. Physical grasp remains failed (RT4).
- [ ] Reach1ms completed batch at50sweeps (1000 world-substeps/s for1world,8000 aggregate for8); do not substitute prepared-kernel throughput or omit collision work.

Authority: runtime/search/per-color contracts, unchanged per-color/runtime math and vocabulary. Keep TileLang with inferred layouts, avoid manual thread/warp tuning; future mutable topology and independent worlds remain required. RT4/RT5 remain open. Baseline measured33.14→11.75ms /199.99→62.62ms after prior search work; the target is not reached.

Engineering result: default local work now uses16 logical vertex rows with inferred layout/thread assignment. Bending directly contracts the same normalized-skew transpose products, removing two3×3 intermediate matrices; original arithmetic remains an explicit oracle. Default sweep completion fuses dual, live history copies and the next reference reset (except after the final sweep). No extra persistent solver buffers/CPU synchronization;99 dispatches removed per50-sweep batch. No material, damping, cap, timestep or color-order change.

21 alternating matched complete-step pairs, frame110:

|Worlds|ad03e18 schedule p50 ms|Optimized p50 /p95 /p99 ms|World-substeps/s|
|---|---|---|---|
|1|11.799|11.300 /11.810 /11.822|88.50|
|8|62.419|41.559 /42.580 /43.232|192.50|

Static compiled resources: registers100→92/thread; driver residency ceiling320→640threads/SM (old1×320 versus new5×128), no local-memory spills. This is not measured achieved occupancy. Threads/layouts in the optimized path are compiler defaults, not manually selected. The eight-world profile still attributes28.61ms to local assembly/solve and3.68ms to discovery in a48.58ms instrumented graph; uninstrumented complete median41.50ms. Profiler differences are not additive production savings.

Rejected defaults: material-class splitting529µs/eight-color8-world probe versus440µs for unsplit tile16; contiguous tiles have no established complete-step benefit. Exact DAT/apply ownership fusion has no stable frame110 gain and regresses dense frame174 by about1.94/2.13ms (median paired1/8-world losses). Keep it explicit-only; fewer launches alone did not improve throughput. These probes exclude full collision/step costs.

Validation:2000 float64 algebra identities (scaled error≤2.46e−15),24 native bending color states (force error≤1.17e−10N, Hessian≤1.44e−6N/m), exact fused dual/history/reference, native color motion≤29.8nm, independent worlds, overflow/topology/material lifecycle and viewer interfaces pass. Both204-frame50-sweep dynamic runs complete; evolving median substeps12.217/44.063ms and aggregate rates55.63/136.30 world-substeps/s including targets, excluding diagnostics. Both still have negative tets and0/49 bilateral loaded hold; eight-world endpoint divergence0.231m. RT4/RT5 remain open; these are not successful grasp validations.

The target remains **unachieved**. The default graph still has2000 traced GPU kernel events. A lightweight dependent graph with2000 kernels costs1.47–1.56ms without physics (unlocked clocks); this indicts the current dispatch decomposition, not all possible GPU algorithms. Reaching1ms requires substantially fewer execution boundaries and lower assembly cost; the present engineering improvements do not establish that the target is feasible on this hardware. Do not count prepared-sweep timings as complete substeps.

Evidence/source hashes/commands: [engineering-results.json](engineering-results.json). All GPU tests ran sequentially. The first resource audit failed without a bound CUDA context; explicitly binding the primary context fixed the read-only attribute query. Original formula AST remains identical after plumbing normalization. Ruff/diff checks pass; external Moto/Newton sources were not modified.

2026-09-25 follow-up: user requests analysis of the remaining throughput gap after736740b; diagnose before further optimization. Solver/contracts/math remain unchanged.

- [x] Measure the current optimized local kernel's hardware behavior, distinguishing static resource ceilings from achieved utilization.
- [x] Audit logical work, memory traffic and world scaling; separate launch/host overhead from assembly and collision costs.
- [x] Quantify the1ms budget and prioritize interventions supported by evidence, with measurement limits explicit.

Current-kernel hardware evidence (native110/color0, temporary authorized counter privilege; no driver/clock/cache policy changes):1/8world grids55/440blocks with128compiler-default threads,84/92registers. Actual occupancy18.23%/35.66% versus41.67% resource ceiling. One world cannot fill the120-block residency capacity; eight worlds have enough queued blocks but remain memory-latency/throughput limited. No-eligible scheduler cycles86.46%/80.61%; DRAM utilization26.40%/75.24%, compute10.41%/17.72%. Loads use6.78bytes per32-byte sector. Source counters report2,284,944 sectors versus748,801 ideal at8worlds (67.2% excessive); this is not a67% time-saving prediction. L2 hits37.19%/32.50% do not by themselves prove a capacity cliff. An earlier current8world sample gives36.10% occupancy/67.16% DRAM, so do not treat unlocked-clock replay values as constants.

Source correlation identifies real traffic: seven copies of the bending-entry condition account for467,992sectors (20.5% of the local kernel), including necessary initial reads. Generated source282 (bending positions) accounts for452,847sectors;464 (tet rest matrices)140,256;473 (tet positions)118,884;148 (membrane rest matrices)102,352. Indirect incidence→element→corner→position/parameter loads and repeated predicate reads are concrete targets. The source hash matches the current generated contracted kernel. Do not equate source-correlated sector shares with runtime shares or assume every guard load can be removed.

Reduced-instrumentation scaling (only zero-based sweep24 has events; same50-sweep numerical graph) reproduced in forward/reverse world order. Complete batch medians for1/2/4/8worlds in reverse order:9.98/11.96/19.31/37.84ms, aggregate100/167/207/211 world-substeps/s. Forward order:12.50/11.37/18.02/37.10ms. The first1world measurement drifted strongly during warmup; full timings are retained, and these are not gains over736740b. Throughput plateaus around4worlds. Host completion beyond the measured graph is about0.11–0.40ms in the reverse run, not tens of milliseconds. The sampled8world sweep has373µs local,157µs search/contact preparation,42µs DAT,51µs apply,27µs dual/history (about650µs with event overhead). These are one sweep's diagnostics, not full-step stage totals. Prior all-stage instrumentation's28.61ms local sum must not be treated as an uninstrumented absolute cost.

Work audit:6603vertices/6553active; one sweep visits123,132material corners,113,910passing coefficient/entry gates, before contact assembly. At50sweeps/eight worlds:2,621,200local3×3 solves plus49,252,800material-corner visits (45,564,000passing gates). A1ms batch therefore requires2.62billion local solves/s and45.56billion enabled material-corner evaluations/s;3×3 inversion alone understates the work. Native110 contact assembly has13.3% occupied logical eight-adjacency slots (not hardware occupancy). Dense per-color apply visits52,824vertices/sweep versus7163in current-color∪complete-DAT-endpoints (86.4% outside that union); eight-world50-sweep dense apply issues at least1.10GB of logical load/store payload plus84.5MB factor resets. These are cacheable logical bytes, not measured DRAM traffic, and previous sparse/fused implementations did not establish a default speedup.

The1ms target allows at most20µs/sweep before prediction and integration.2000dependent tiny dispatches alone measured1.47–1.56ms, so the existing dispatch decomposition also fails that budget. This does not explain away the remaining local work or prove that every alternative is impossible. There is no measured basis yet for promising1ms on this GPU with this full scene/law/budget.

| id | severity | finding | evidence | suggested action | done-status | user-action |
| --- | --- | --- | --- | --- | --- | --- |
| RT7 | P1 | Local assembly has repeated global predicate reads and uncoalesced position/parameter access. | Current-kernel source/counter audit above;67.2% excessive sectors, repeated guard sites20.5% of sectors. | First test explicit stable index/predicate reuse and a material/position access layout matching logical tiles; preserve per-color states and mutable-topology invalidation. Require lower sectors/stalls and complete-step gains. | open | y |
| RT8 | P1 | Current stage boundaries and dense state traffic exceed the latency budget. |2000kernel events;1.47–1.56ms tiny-chain probe; native110dense apply52,824visits versus7163required union. | Reduce redundant apply/reset and empty guarded launches with explicit ownership; fuse only where dependencies and resource residency permit. Earlier slower DAT fusion is not a default. | open | y |
| RT9 | P1 | Current local instruction volume also exceeds the1ms budget at ideal issue throughput, under the measured-state work assumption. | Offset-specialized native110 eight-color interval:23,339,696warp instructions;50repetitions at24SM×4issue/cycle×1.89GHz imply6.432ms before any stalls or other stages. | Reduce material/address/control instruction work with numerical equivalence checks; profile remaining full-runtime cache traffic. This is not proof that all implementations are infeasible. Moto review below identifies element-level linearization reused within a sweep as a separate algorithm experiment, not an approved equivalent optimization. | open | y |

Priority: RT7's repeated loads and access layout first; address sparse contact work and RT8's repeated traffic/boundaries using complete-step checks. Merely increasing world count or enlarging a fused kernel does not fix the observed access pattern. RT4/RT5 and the1ms target remain open. Solver source is unchanged during this diagnosis. Diagnostic scripts pass Ruff; compact counters, source correlations, forward/reverse timing and work counts: [bottleneck-results.json](bottleneck-results.json).

2026-09-25 user authorizes implementing the diagnosed bottleneck fixes, starting from f50cda4. RT7/RT8 actions accepted; overall throughput target and physical tickets remain open.

- [x] Remove measured repeated predicate/index loads; validate unchanged native outputs and inspect generated code/counters.
- [x] Compare access-layout changes and complete-step throughput with preparation included; retain only measured improvements.
- [x] Recheck native/color/runtime lifecycle and evolving dynamics for adopted changes; report actual remaining target gap.

Adopted result: bind stable bending-entry predicates/corner indices once per local invocation and use contiguous logical vertex tiles. Original coefficient/geometry branches, arithmetic/reduction order and per-color DAT remain. Threads/layouts are compiler inferred. Default adds no persistent buffers, dispatches or CPU synchronization; eight-world register count remains92. The prior contracted striped schedule remains an explicit oracle.

21 alternating matched complete50-sweep pairs (native110, h=1/480, same restored incoming state; unlocked clocks):

| Worlds | Prior p50 ms | Adopted p50 ms | Median paired saving ms | Faster pairs |
| --- | --- | --- | --- | --- |
| 1 | 10.194 | 10.046 | 0.167 | 14/21 |
| 8 | 36.973 | 35.192 | 1.697 | 21/21 |

Only the eight-world gain is established, about5% and227world-substeps/s; one-world differences remain within noise. The1ms target remains roughly10×/35× away. Dense failed-physics frame174 gives22.458→22.633ms /64.329→63.601ms; modest eight-world benefit only. Baseline repeated endpoints scatter about65µm at frame110, similar to cross-variant differences; full trajectories are not bitwise-equivalent. Do not compare these unlocked-clock values with older turns as causal speedups.

Native110/color0/eight-world hardware counters: global load sectors2,284,858→1,936,159 (−15.3%), ideal sectors748,801→676,467; useful bytes per32-byte sector6.780→6.931. Sampled DRAM reads11.855→11.522MB (−2.8%). Much eliminated traffic was cache-served; fewer sector visits are not proportional time savings. Reference transpose plus position copies lowers sectors further to1,542,807 but DRAM reads remain12.158MB, and complete eight-world steps regress. Retain these as explicit diagnostics only. Their339,076/418,308bytes per world and one preparation dispatch/substep are included; the position copy additionally publishes254,189,088logical bytes per eight-world50-sweep batch. Sparse apply with its membership construction also provides no established complete-step gain and remains nondefault. The adopted default still has the prior2000dispatch structure; this turn does not remove RT8's boundary cost.

Validation: original numerical AST oracle matches f9c3e08; access alternatives give exact local displacements across frames56/110/156 and material-reference edits. Two-world initial/edit/topology replacement/reset lifecycle checks are exact for all four new options. Native regenerated-contact color sweeps agree within29.8nm; adopted four-world test within14.9nm. Runtime batching, material/viewer interfaces and collision reuse gates pass. Ruff, shell syntax and diff checks pass. GPU jobs were sequential; profiling used temporary authorized counter access without changing clock/driver policy. Source import into Nsight reports warned because temporary compiler files had expired; generated source was exported separately.

Both204-frame dynamic runs finish, but physical validation still fails. One/eight-world median batch10.106/34.157ms, evolving aggregate66.73/167.05world-substeps/s including target updates. First frame-end inversion123 in both; minimum volume ratios−0.651/−0.680, worst contact depths0.277/0.252mm, bilateral loaded hold0/49. Eight-world position divergence reaches0.051m. Completion is not successful grasp, and these different evolving trajectories do not establish causal dynamic speedup. RT4/RT5 remain open. RT7/RT8 also remain open: measured access improvement is partial and the1ms target is unmet.

Compact evidence, source hashes and reproduction commands: [access-results.json](access-results.json). Moto/Newton sources and numerical laws are unchanged.

2026-09-25 user authorizes redesigning the pipeline to resolve memory traffic and reach the unchanged1ms complete50-sweep batch target, following65518eb. Continue under runtime/per-color/search contracts and unchanged math; preserve mutable independent worlds and inferred TileLang layouts.

- [x] Redesign ownership/publication across colors, including DAT-affected remote vertices, without weakening the numerical map.
- [x] Implement deferred position publication with separate immutable input/output displacement/factor banks; verify native states, topology/material lifecycle and contact branches.
- [x] Measure complete1/8-world substeps with all preparation/search costs; inspect remaining traffic and synchronization rather than treating launch savings as speedup.
- [ ] Reach1ms complete50-sweep batch; keep physical/reproducibility and throughput tickets open until verified.

Pipeline redesign result: implemented separate immutable displacement/factor banks with deferred canonical position publication; material-only shared neighborhoods; immutable packed-offset specialization; a checked cooperative whole-color interval; and element-ordered material streams with per-color scratch. Topology replacement rebuilds all plans, material values remain live, and no numerical CUDA helper or manual thread/warp layout was introduced. Cooperative scheduling is explicitly backend-specific; split scheduling remains the default. No redesign reaches the target.

Matched complete50-sweep medians below each have their own alternating baseline; do not compare unlocked-clock baselines across rows as gains. Frame110 setup, same saved incoming state within each pair;11pairs for the first three,15for the others:

| Pipeline |1world before→after ms|8world before→after ms|Decision|
|---|---|---|---|
|Deferred apply|8.947→8.916|31.228→31.554|No8world gain|
|Material neighborhoods|8.948→9.456|31.200→35.373|Slower|
|Deferred＋neighborhoods|10.229→10.529|31.197→35.711|Slower|
|Packed offsets|8.898→8.537|30.806→29.827|Small gain; explicit option|
|Cooperative color interval|9.028→8.922|29.917→37.098|Slower8world|
|Material stream, component-major scratch|8.914→8.937|31.702→37.026|No full-step gain|

An earlier array-of-records material scratch took11.377/48.156ms against8.951/31.792ms. Component-major writes improve that prototype substantially, but still lose to the split baseline. Offset specialization at dense failed-physics frame174 gives19.592→18.807ms /56.092→55.105ms (11pairs), with unchanged budget/laws. Default remains split; do not count the few-percent offset gain as completing the requested redesign/target.

Actual full graph kernel events: split2000, deferred1650, cooperative850, stream2400. Cooperative retains24grid barriers/sweep; a resource query derives and checks its resident grid without changing compiler-default128threads. Eight-world registers/SM residency ceiling: split92/5blocks, offsets96/5, deferred second stage96/5, neighborhood89/5, cooperative168/3, stream66/7 then84/5. These ceilings are not achieved utilization. Neighborhood dynamic shared allocation is2808bytes/block, included in the corrected occupancy query. Extra8world persistent storage: deferred845,184bytes; neighborhoods10,699,648; combined11,544,832; cooperative5,242,912; stream17,827,328. Offset specialization adds none. No new host synchronization between colors or sweeps.

Warm native110/color0 counter diagnostics: split1,936,301global load sectors and3,478,597warp instructions; offsets1,868,407/3,285,909; neighborhoods1,419,117/3,798,818. Stream's two stages total2,471,545sectors and3,616,822instructions. Neighborhood reduces global sector visits while increasing instructions; stream improves first-stage occupancy but adds scratch/reduction work and400dispatches. Warm diagnostic DRAM reads are424/464/289KB, and144+102KB for stream. This probe repeats local kernels without intervening runtime traffic: it is not a full-graph cache-miss profile and cannot be compared causally with earlier11MB samples. Do not sum profiler stage durations to predict complete-step savings.

The eight offset-specialized local colors execute23,339,696warp instructions. For **the same instruction count**, perfect issue at the device-reported24SM×4warp-instructions/cycle×1.89GHz takes6.432ms for50repetitions, with zero memory stalls and no collision/DAT/history cost. This is a current-generated-code estimate using one valid native110 sweep, not the measured instruction total of a dynamic50-sweep step, a fixed-clock guarantee or a universal lower bound. It identifies an instruction/work problem in addition to memory/dispatch traffic; memory-wait elimination alone at unchanged instruction count cannot establish1ms.

Validation: deferred and deferred-neighborhood paths exactly match split positions/displacements/DAT factors over all colors in two-world native56/110/156 probes, including truncation of remote vertices. Cooperative traces match all colors exactly for those states and eight-world110. Offset and final streamed native color errors≤29.8nm; original numerical AST still matches f9c3e08 after representation normalization. All six prototype pipelines pass independent material-edit/reset/replacement tests, including odd color counts and captured execution. Batch, collision reuse and viewer/material interfaces pass. Two implementation mistakes (grouping-key order and transposed scratch-view shape) were corrected before the final gates. Stream's regrouped per-corner accumulation remains diagnostic; no broader force-branch certification or physical acceptance is claimed.

Fastest candidate `offsets` completes204frames in1/8worlds: evolving median batches9.414/32.824ms and aggregate69.05/179.19world-substeps/s including targets. Physics still fails: first inversion123/122, worst volume ratio−1.067/−1.600, worst contact depth0.341/0.473mm, bilateral loaded hold0/49, eight-world divergence0.0497m. Completion is not grasp success; no causal motion comparison is inferred from different atomic-order trajectories. RT4/RT5, RT7/RT8/RT9 and the1ms goal remain open. This turn has not fulfilled the throughput request.

Compact matched measurements, counters with units, resource costs, source hashes and commands: [pipeline-results.json](pipeline-results.json). GPU jobs ran serially; temporary existing counter authorization was used without driver/clock changes. Ruff, shell syntax and diff checks pass. Moto/Newton sources remain unchanged.

## Assembly work reduction — 2026-09-25

User: “那你就想办法大幅减少装配总量 不能让这些非计算核心占用大部分时间”.

- [ ] Reduce repeated material/address/control assembly work, preserving the original local numerical map and per-color DAT.
- [ ] Validate components, native colors, independent-world mutation/reset/replacement before measuring complete 50-sweep batches.
- [x] Report instruction/work reduction, preparation/storage cost and matched1/8world latency; keep the1ms target and physical failures open until verified.

Inspect `contracts/per-color.md`, `contracts/runtime.md`, `contracts/vocabulary.md`, `math/per-color.md`, `math/runtime.md`. First evaluate an equivalent direct bending gradient and per-substep tet invariants; preserve the existing formulas as explicit oracle. No change to current-state evaluation, material parameters, sweep budget or contacts.

First assembly candidate: direct-gradient float64 identity2000cases (max6.54e-13), finite-difference max1.61e-8; original float32 bending force/Hessian max2.33e-10N/1.91e-6N/m and native tet exact on56/110/156. Native all-color positions stay within29.8nm. Matched11pair frame110 full steps: offset baseline→assembly9.754→9.971ms at1world,29.758→29.895ms at8world; median paired savings−0.152/−0.033ms. No adoption or acceleration claim. Raw `results/assembly-paired-v1.json`.

Final evidence: [assembly-results.json](assembly-results.json). Seven explicit assembly variants were tested; default remains unchanged and allocates no new tet cache. No new thread/warp hint or scheduling barrier. Complete paired50-sweep frame110 medians, each row with its own alternating baseline:

|Candidate (baseline)|1world before→after ms|8world before→after ms|Result|
|---|---:|---:|---|
|Direct bending + tet preparation (`offsets`, branchless v2)|8.556→8.783|30.673→30.203|No useful general gain|
|Per-vertex serial (`bound`)|8.634→21.558|33.539→43.088|Rejected: insufficient parallelism|
|Serial contacts (`offsets`)|8.404→10.460|29.510→31.975|Rejected|
|Six-entry Hessian (`offsets`)|9.167→9.223|29.762→29.615|About1% paired gain only|
|Four-way grouping (`offsets`)|8.375→10.076|29.510→28.186|8world improves4.5%;1world regresses|
|Four-way + six-entry Hessian (`offsets`)|8.437→10.093|29.592→28.375|No further gain; not adopted|

Actual8world native110 sweep: offset baseline23.339M issued warp instructions; symmetric22.034M; four17.788M; combined17.052M (−26.9%); serial16.036M (−31.3%). Combined global request sectors rise13.580M→15.407M (+13.5%); this is requested cache-line traffic, not DRAM bytes. It keeps96registers and compiler128threads, reducing local grid440→224blocks. Serial drops to56blocks and requests24.745M sectors despite fewer instructions. Thus arithmetic/reduction deletion is real but does not establish proportional latency savings. Baseline issued instruction categories: floating53.6%, integer18.8%, control10.9%, load/store7.1%, movement6.8%, other2.8%; these are not time fractions, and non-floating work is not all removable.

Native56/110/156 all-color maximum position error remains29.8nm for every candidate. Component tests cover all four force/Hessian classes; retained numeric tolerances pass for symmetric/four/combined, including worst absolute tet Hessian difference0.0078125N/m under the existing relative tolerance. Two-world damped-tet and cloth material/rest edits, replacement (including odd colors), reset and captured execution pass for symmetric/four/combined; original batched identity/history/overflow/replacement checks pass. The `bound` tet-cache path fails the strict dynamic position gate:1.655e-7m at rtol1e-5/atol1e-7; it remains diagnostic-only, with no relaxed threshold or adoption. Timings of rejected paths are diagnostic evidence, not eligible production results.

Tet preparation would own311296bytes/world and extend the existing once-per-substep preparation dispatch; its full cost is included in paired timings. Early pairs used that common allocation in both variants; final default/symmetric/four paths omit it entirely. Four/symmetric add no persistent buffers or dispatches. Full dynamic grasp was not re-certified because no candidate qualifies for adoption; existing RT4/RT5 failures and the1ms target remain open. No claim of major throughput improvement. An asynchronous mathematical-scope question asks whether material Hessians may be reused across sweeps; no answer has arrived and that approximation has not been implemented.

2026-09-25 follow-up explanation (no algorithm change): user asks why reuse cannot cross sweeps and why assembly is expensive. [x] Distinguish exact reuse of fixed substep/rest data from lagging current material blocks; [x] explain material/contact evaluation, gather/reduction and measured instruction overhead separately from the3×3 solve. Cross-sweep material-block reuse is possible as an altered iteration: keep force/contact current, use an older material block as a preconditioner. It does not establish identical finite-budget motion or convergence; current-normal/contact/dual-dependent blocks are not constant. Current “assembly” includes constitutive evaluation, not only matrix scatter. Native8world×50sweeps visits49.253M material corners (45.564M pass entry gates) for2.621M vertex solves. Counter opcode shares are instruction shares, not a time breakdown; the current implementation is not shown optimal.

## MotoSim source review — 2026-09-25

User: “你去学习一下motosim”. Read-only review of Moto production AVBD against vertex_lab; no math or default changes authorized by this review.

- [x] Trace live material assembly, local factors, contact updates and reuse boundaries from production call sites.
- [x] Distinguish reusable engineering from changes to the current nonlinear per-color iteration; record source-backed conclusions.

Reviewed current Moto working-tree production path (not a clean upstream revision; existing dirty files left untouched): `src/nonlinear/outer_graph.cu:320` → `FamilyProblem::compute_approximation` (`family_problem.cpp:168`) → `prepare_bulk` (`:64`) → `device_bulk::linearize` → AVBD `Live::assemble` (`src/global_only/avbd/live.cu:479`) → `DirectionSolver::solve_direction` (`branch.cpp:71`) → `Solver::sweep` (`solver.cu:1108`). The AVBD branch's `material_local` and `factor_bulk` hooks are no-ops, not omitted bulk assembly: bulk linearization precedes them. Production Moto AGIPC remains separate from the deleted Newton experiment and is not proposed for restoration.

- Each bulk assembly evaluates each triangle/hinge/tet once at its input state, emitting all supported force entries and diagonal/off-diagonal blocks (`src/world/bulk.cu:625,741,809`; `src/world/volume.cu:661`). Shell STVK contraction uses four scalar outer-product weights rather than a materialized F-space Hessian (`bulk.cu:708`). This saves shared constitutive evaluation, but writes more than only vertex-diagonal blocks; a3–4× complete-step gain does not follow.
- Moto's color solve evaluates `A*x-b`, where x is the current correction to the assembly reference, then adds contact forces (`src/global_only/avbd/local.cuh:115–175`). It retains the local bulk block/base residual and contact projection across strong-local steps, and recomputes the clamp and3×3 contact stiffness inside those steps. Defaults are8local steps for3D vertices and16for9D robot blocks (`solver.hpp:8`). These are not8/16full sweeps; vertex3×3 LU is recomputed, not universally cached.
- The outer loop reassembles before each production sweep (`outer_graph.cu:320–331`); endpoint metrics also call `prepare_bulk` (`family_problem.cpp:367–384`). Thus “one material evaluation per element per assembly” must not become “only once per physical step” or “only one assembly per sweep including audits.” Substep damping references are prepared once (`bulk.cu:1199`); contact projections/coloring are refreshed through `solver.cu:1071`. Moto uses outer CCD, not vertex_lab's per-color DAT.
- Main algorithm distinction: Moto reuses a local linearized bulk equation through colors, approximately `r_bulk(q_bar+d)=r_bulk(q_bar)+A*d`; vertex_lab reevaluates the original nonlinear corner force/block at each color-entry configuration (`src/vertex_lab/tile_sweep.py:109`, `docs/math/per-color.md`). Transplanting Moto's schedule therefore changes both the force evaluation and tangent refresh schedule, not just caching an otherwise identical Hessian. Moto also requests projected material curvature (`branch.hpp:21`); its matrix is not automatically the same as vertex_lab's native local blocks.
- Transferable proposals for RT9: separate constitutive evaluation from repeated local equation updates; preserve compact low-rank element operators where profitable instead of copying Moto's full CSR/contribution/publication pipeline. If experimenting with a fixed material linearization, retain off-diagonal response to every accepted displacement, including remote vertices moved by DAT; diagonal-only reuse does not reproduce Moto. Refresh across multiple sweeps would be a further experiment, not behavior already established by Moto. These numerical changes remain unapproved; the earlier question about lagged Hessians has no answer.

Read-only source tracing, no GPU benchmark or algorithm changes this turn. Source architecture establishes reuse scope, not Moto speed or the1ms target. RT7/RT8/RT9 and physical failures remain open. Review takeaway: repeated nonlinear evaluation per corner is a property of our preserved Newton-derived iteration, not a universal AVBD requirement; earlier performance reasoning must keep that distinction explicit.

## Element material linearization experiment — 2026-09-25

User: “改”, following the Moto source review. Authorizes the independent TileLang path with once-per-sweep element material linearization, full off-diagonal response, current contact and per-color DAT.

- [x] Document the experimental equation and refresh boundaries before implementation.
- [x] Implement element preparation and repeated sparse local updates; preserve independent mutable worlds and compiler-inferred layouts.
- [x] Verify reference force/diagonal blocks, cross-vertex coupling, DAT response and lifecycle; compare same-state5/10/20/50sweeps before full dynamics.
- [x] Measure complete1/8world50-sweep batches and evolving motion/contact/hold; report preparation/storage and remaining failures.

Main runtime/per-color contracts remain unchanged; see the independent `contracts/linearized-material-experiment.md` and `math/linearized-material.md`. No default adoption from compilation or timing alone.

Sparse prototype: native snapshot force/diagonal and complete off-diagonal blocks pass CPU/original-component checks on56/110/156. Material-force error≤5.14e-6N; diagonal absolute difference≤0.058594N/m passes the existing relative tolerance (not an absolute5e-3 bound). Float64 tension-state full-membrane finite-difference error5.79e-8; damped cloth/tet, zeroing, independent worlds, material/rest edits, replacement and graph/eager checks pass. Three prepared-sweep CPU displacement comparisons≤4.92e-11m; native110includes one DAT change outside the active color.
Full-sparse paired11-repeat native110 timings (1/8world,50sweeps): 8.876→15.708ms, 39.009→139.681ms. Slower; no adoption. Extra16,699,624bytes/world. Instrumented captured-stage events identify full matrix assembly as the dominant new cost (about10.14/82.03ms at1/8world); event insertion inflates complete latency, so these are diagnostic attribution only. Evidence `results/linearized-paired-v1.json`, `linearized-stages.json`, `linearized-states-v1.json`.
Follow-up compact implementation retains the same affine equation through element-operator application and assembles only diagonal blocks/force. It removes off-diagonal storage and its source lists, reducing additional storage to8,018,536bytes/world before further changes. Full-sparse implementation is retained as a mathematical oracle. A diagnostic selector initially omitted bending/tet response when probing the compact path; the production path included them. Corrected before the final compact checks; no tolerance relaxed.

Final factored path (`pipeline="linearized"`): membrane28floats/element, bending14, tet43; force and vertex diagonal are assembled once per sweep and off-diagonal action is evaluated from element displacement gradients. The full-sparse path remains an independent diagnostic oracle. Three preparation dispatches plus one diagonal-assembly dispatch per sweep add200kernel events to the existing2000-event50-sweep graph; no added host synchronization or manual thread/warp layout. Native scene additional storage6,093,800bytes/world (48,750,400for8world). These are owned buffers, not measured DRAM bytes.

Final validation: native56/110/156 initial force errors≤5.14e-6N; diagonal differences≤0.027344N/m pass unchanged relative/absolute gates. Independent full sparse matrix, translation-null/symmetry, factored affine response and CPU color solves agree (maximum color displacement error4.46e-11m). The110trace exercises remote DAT publication. Damped cloth/tet, zero-coefficient refresh, independent material/rest mutation, odd-color topology replacement, reset and batch-capture versus isolated-eager checks pass. Original numerical formula AST remains unchanged; Ruff and diff checks pass.

Same incoming state,5/10/20/50sweeps, dt1/480: maximum native-versus-linearized position difference38.16μm over the three states. RMS original nonlinear force residual mostly tracks native; at156/50 it is0.000654→0.000448N, without a general convergence-speed claim. Force probes use the last solve contact geometry, not an independent re-detected endpoint certificate. All raw motion, force, penetration, volume, velocity and energy values are in [linearized-results.json](linearized-results.json); plots are `results/linearized-state-{56,110,156}.png`.

Final21pair complete50-sweep native110 timings with the pre-existing Viser example temporarily suspended and subsequently resumed:

|Worlds|Native offsets ms|Factored linearized ms|Result|
|---|---:|---:|---|
|1|9.095|12.346|35.7% slower|
|8|38.250|73.085|91.1% slower|

Earlier same-state/prototype timings had the viewer live; final paired figures above supersede them for the speed comparison. Desktop graphics and unlocked clocks remain. Final instrumented event attribution:8world element preparation≈7.03ms, diagonal assembly19.35ms, color-local updates30.94ms. The instrumented graph adds event nodes and changes elapsed time; these locate remaining work, not an additive complete-step prediction. Compiler selects128threads; local80registers/thread, diagonal assembly56, neither reports thread-local storage. Lower registers alone did not improve throughput. Reusing a model for one full vertex pass still incurs preparation, diagonal reduction and another neighborhood operator application; the implementation has not amortized these costs.

Fresh204-frame dynamics,4physical substeps/frame and50sweeps/substep: native1world and linearized1/8world all complete but fail physical acceptance. First inversion122/123/122; worst volume ratio−1.412/−1.192/−1.496; peak cloth-finger penetration0.246/0.244/0.250mm; bilateral loaded hold0/49 in each run. Linearized8world final position spread0.2406m remains an open reproducibility/physics issue; isolated deterministic lifecycle tests do not certify contact-rich identical trajectories. Evolving complete batch medians10.363/14.235/78.395ms respectively; aggregate rates including target handling68.39/49.87/90.48world-substeps/s. Do not attribute differing dynamic shapes or inversion extrema solely to the algorithm amid atomic-order divergence. Visual comparison: `results/linearized-motion.png`.

Decision: implementation and experiment delivered; no default adoption, no successful-grasp claim, no throughput-goal completion. RT4/RT5 and RT7/RT8/RT9 remain open. Moto/Newton files untouched. Evidence commands, source hashes, checks, stage resources, matched samples and dynamic summaries are consolidated in [linearized-results.json](linearized-results.json).

### Regression explanation — 2026-09-25

User: “怎么还更慢了呢？？”

- [x] Trace actual old/new work and explain the regression without changing the algorithm. Inspected the experimental contract/math above, `runtime._advance`, `LinearizedLocal.prepare`, compact diagonal gather and `tile_sweep.update_color`, plus Moto `local.cuh:115–175` and `solver.hpp:8`.

Native colors partition vertices: each active vertex is updated once per sweep, not once per color. Native material evaluation and local accumulation are fused. The candidate removes repeated nonlinear element evaluation, but introduces element-factor preparation, a separate incidence gather for reference force/diagonal, then another incidence traversal to apply the full frozen operator during vertex updates. Fifty sweeps rebuild the model fifty times; there is no fifty-use setup amortization. Moto's local loop reuses an already computed bulk row residual and diagonal for eight local vertex iterations (sixteen for robot blocks); the candidate retains one update per vertex and does not obtain that reuse. Those local iterations are not full propagation sweeps, and copying their count is not an established remedy.

The matched complete timings establish the regression. Additional200dispatches and48.75MB of eight-world owned buffers establish extra work/storage, not a measured bandwidth or cache-miss cause. Instrumented preparation/gather times locate expensive new stages but cannot additively explain the34.835ms matched eight-world regression: their graph is perturbed and lacks a matched native stage breakdown. This implementation failed to make saved nonlinear work exceed setup plus operator-application costs; it does not establish a TileLang limitation or invalidate material linearization generally. No new GPU run or numerical change for this explanation; throughput and RT8/RT9 remain open.

### Moto assembly port — 2026-09-25

User: “你可以直接按照moto的来吗 不要耽误时间”, clarified: “我说的是让你学习moto如何做装配 不是让你学习moto的strong local solve”. The initial strong-local interpretation was incorrect; its uncommitted code/docs were removed. Keep one original local update per vertex; do not increase the solve budget.

- [x] Trace Moto element contribution generation, destination indexing and reduction.
- [x] Port the assembly workflow in TileLang while preserving the experimental linearized material equations, current neighbor coupling, original update count and per-color DAT.
- [x] Verify assembly against the existing independent oracle and measure matched complete1/8world50-sweep costs, including preparation.

User then requested workflow analysis first: “特别是都需要哪些量 能不能并行 如何归并 如何同步”. Implementation paused; no assembly or solver numerical change in this follow-up.

Verified Moto static assembly:

- `src/assembly/layout.hpp:21`: source slot is `offset + component * element_count + element`; triangle54scalars, hinge/tet90scalars include force plus unique symmetric Hessian entries.
- `src/world/bulk.cu:625,809` and `src/world/volume.cu:661`: per-element kinematics/constitutive calculation produces final force/block contributions. Diagonal3×3 blocks emit6entries, off-diagonal blocks9entries, one block triangle only. Moto's constitutive formulas are not interchangeable with vertex_lab's.
- `device_scalar_assembly.cuh:54,109`: static contributions write owned slots; they do not atomically scatter numeric FEM contributions. Dynamic/contact assembly has separate atomic paths.
- `src/linear_system/device_linear_system.cu:1067–1151`: structural compilation sorts destination keys and builds groups/row/block maps. `:294` numeric group reduction reads source values in slot order using compensated summation; groups run independently. `:447` publishes canonical block/row storage; `:1197–1230` refreshes numeric values with the compiled structure.
- This path is invoked through outer approximation preparation. Its reuse is not evidence that a material matrix can remain valid across arbitrary nonlinear VBD sweeps.

Required data and lifetime:

|Phase|Required inputs/outputs|Parallel ownership / reduction|Required dependency|
|---|---|---|---|
|Structural preparation|Element vertex IDs, colors, source-slot→force/matrix destination, group source lists, canonical blocks and transpose-aware adjacency|Independent worlds; sorting/group construction on structural changes. Rest/material coefficient changes refresh numeric invariants; tearing/reindexing rebuild structure|Complete plan publication before numeric consumers; no plan mutation while in flight|
|Physical substep|Prior positions/velocities, targets, timestep, masses, rest gradients/measures, damping prior metrics/angles; predicted inertial targets|Vertex and element work across worlds; invariant material data is reused only until edited|Prediction/prior publication before dependent material/contact stages|
|Element contribution generation|Current reference positions and material data → element force and selected tangent blocks|Elements×worlds independently write component-major unique slots; no shared destination write or FEM atomic add|All relevant producers complete before group reduction|
|Numeric reduction|Precomputed source lists and already-computed scalar contributions → force vector and canonical matrix entries|Groups×worlds independent; one writer per destination. Moto uses compensated serial summation inside each group|Completed sums before local solves; output may directly target final storage if ownership is verified|
|Current color|Material force/diagonal, inertia, current neighbor positions and contact projections/dual/stiffness → one3×3vertex update|Vertices×worlds independent with Q read-only; reduce incidences per vertex|All proposed displacements complete before DAT|
|DAT and apply|Current complete candidate set and proposed displacements → minimum vertex factors → all affected positions|Candidates independent until endpoint min-reduction; apply has unique vertex writers, including vertices outside current color|DAT reduction complete before apply; apply complete before next color|
|Sweep end|Published positions and current contact state → original dual/history|Independent contacts/worlds subject to original history construction|Complete before next sweep contact/material consumers|

Native VBD only needs three force components and six independent local Hessian entries per vertex (current code often stores nine). It does not need an assembled global tangent. However the current frozen-within-sweep experiment needs full neighbor response `f_i(x)=f_i(ref)-sum_j K_ij*(x_j-ref_j)`; a stored sparse implementation must retain off-diagonal blocks, or an element-factor implementation must recompute their action. Caching only the diagonal is not the same equation. Prescribed vertices skip local solves but their motion still enters neighboring material/contact forces. A block `K_ij` is generally not symmetric; only `K_ji=transpose(K_ij)` permits one-sided storage.

Candidate assembly organization, not yet implemented: calculate final contributions while element geometry is local, write fixed component-major slots, then perform only pre-indexed numerical reduction. Avoid the existing reduction-time shape/tangent contraction. Where possible map each group directly to final canonical storage and force/diagonal outputs, eliminating a separate publish copy. This follows Moto's assembly separation; performance is not established and full sparse output can increase bytes versus factored storage.

Synchronization: ordinary same-queue dispatch dependencies suffice between producer/reduction/solve stages; no CPU wait or device-wide host synchronization is needed per color. A workgroup barrier cannot synchronize different element producers. A persistent fused kernel would need supported device-wide coordination, so it is not assumed for portability. Worlds can batch each phase; different colors remain ordered by DAT/apply. Contact refresh and material preparation could overlap only with an identical read-only position snapshot and disjoint writes; no overlap is presently measured or promised. Separate tri/hinge/tet launches on one queue are ordered, although elements within each launch execute in parallel. Contact refresh/search and history retain their own additional dependencies.

The new strong-local files/options were removed; original update counts remain. No fresh performance measurements for this analysis. Assembly-port verification and RT8/RT9 remain pending.

User: “做吧”. Proceed with the analyzed assembly organization under `contracts/element-assembly-experiment.md`; existing `math/linearized-material.md` remains unchanged. Compare against native and prior linearized complete steps. No strong-local work is authorized by this implementation request.

Implementation follows the analyzed separation in three measured representations. The initial scalar-source full-matrix port passed block/force/affine/DAT oracles but cost15.23/124.15ms at1/8world versus10.15/38.83ms native. Fixed-state eight-world50-preparation reduction alone cost68.27ms (isolated graph, not additive physical-step attribution). Shared block source-base lists plus contiguous canonical blocks reduced allocation29.83→15.59MB/world and plan preparation2.36s→0.026s/world; complete8world still104.97ms versus38.57ms native, and107.52ms versus73.24ms prior linearized. It remains an explicit full-matrix comparison, not the active `element_assembly` path.

The retained compact representation emits only force/diagonal contributions and the existing full element factors: triangle55, bending50, tet79floats. It keeps the same neighbor response and removes constitutive/shape contraction from the reducer. The material equation, original local3×3update, DAT and budgets are unchanged. Compensated source summation may change FP32 ordering. Additional storage8,811,760bytes/world; full matrices are not secretly retained by this path.

Validation: native56/110/156 force/diagonal and full factored affine response pass unchanged gates; maximum CPU color-displacement difference4.55e-11m, including one remote DAT change at110. Damped small cloth/tet and zero refresh pass. Full-matrix variants additionally passed every canonical block against float64 and sparse oracles before representation trimming. A benchmark harness lifetime bug in the first linearized-baseline comparison released a captured baseline's owned buffers; retained graph owners fix the illegal access before accepting measurements. The failed run is not used as timing evidence.

Final21 alternating paired complete50-sweep substeps (frame110, h=1/480): native→compact element assembly9.237→12.746ms at1world and38.330→86.238ms at8worlds. Separate prior-linearized pairs12.112→12.834ms and73.610→87.931ms. No speedup or default adoption. Isolated fixed-state50-preparation graphs: prior→new3.380→3.798ms /27.003→38.987ms; numerical reduction2.497→2.690ms /20.064→24.944ms. These isolated times are not an additive complete-step partition. Extra storage8,811,760bytes/world; measured host plan/upload3.1/21.6ms for1/8world, excluding JIT. Preparation adds200dispatches per50sweeps, as did prior linearized; no added host synchronization. Compiler chooses128threads, local80registers, no local spills. Lower reducer registers26/28 versus56 did not improve throughput.

Lifecycle/rest/material/zero/reset/replacement and captured independent worlds pass; different bending connectivity with the same packed layout also matches independent execution exactly. Same-state5/10/20/50-sweep probes give at most38.152µm native-versus-candidate position difference; they do not establish general convergence improvement. Both204-frame dynamic runs finish but fail physical acceptance: first inversion123, worst tet-volume ratios−1.169/−0.935, bilateral loaded hold0/49, eight-world final position spread0.243m. Complete evolving batch medians14.181/91.878ms. Original formula audit, Ruff and diff checks pass. RT4/RT5/RT7/RT8/RT9 and target remain open. Reproduction, source hashes, all paired samples and validation: [element-assembly-results.json](element-assembly-results.json).

### Algorithm work diagnosis — 2026-09-25

User requests the actual algorithmic bottleneck behind the order-of-magnitude throughput gap, rather than another implementation excuse. Diagnosis only; freeze solver and pipeline changes.

- [x] Quantify native per-substep numerical work and dependency depth, distinguishing local3×3 inversion from nonlinear material/contact evaluation.
- [x] Identify dominant material work by fixed-state counterfactuals using the same compiled native kernel; separate these diagnostic timings from complete-step latency.
- [x] Reconcile measured hardware limits and algorithmic reuse opportunities; do not present compiled-instruction estimates or logical byte counts as universal lower bounds.

Authority inspected: runtime/per-color contracts and math; existing bottleneck/access/pipeline/assembly records. Existing source counters and the2000-dispatch empty-chain probe are retained as evidence, not repeated unnecessarily. The previous assembly experiment remains nondefault and is not the baseline for this diagnosis.

Native work is a nonlinear sparse-neighborhood update, not a supplied3×3 system: each vertex first accumulates current material/contact forces and local blocks, then adds inertia and solves. One sweep visits113,910enabled material corners for6553active vertices (17.38corners/solve). At8worlds×50sweeps:13,142,400membrane,26,048,000bending and6,373,600tet evaluations, plus2,621,200local solves and contacts. All16,280enabled hinges pass the native110 geometric gate: the fixed-state budget includes26.05M current-angle atan2 evaluations and78.14M normal/edge square roots before gradient/curvature/damping. Bending is57.2% of enabled corner calls, not57.2% of total time.

Fresh21-round interleaved ablations, **same compiled native kernel/grid** and fixed native110 Q/contact state;50×8local dispatches, no physical advance:

|Work retained|1world ms|8world ms|
|---|---:|---:|
|Full native local update|4.067|17.916|
|Skip membrane evaluation at coefficient gate|3.687|15.604|
|Skip bending evaluation at coefficient gate|3.489|14.038|
|Skip tet evaluation at coefficient gate|3.934|16.168|
|Skip all material evaluation; keep traversal/gates/contact|3.032|10.642|
|Keep materials; omit contact incidence|3.530|15.402|
|Material traversal/gates and solve; omit contact incidence|1.933|8.198|
|No incidences; original solve/mapping/reductions/factor reset|1.243|5.980|

These are cost counterfactuals, never simulation settings: each measurement restores inputs; no ablated trajectory is advanced. Removing work changes dynamic branches/cache behavior, so differences do not add to a production time partition. Bending is the largest material sensitivity, but skipping **all** material evaluation does not explain away the full cost. The5.980ms residual still includes generic assembly scheduling/resources and is not the minimum cost of3×3 solves. Q/dual remain unchanged; restored baseline displacement is bitwise exact.

Separate supplied-system diagnostic: assemble actual native110 local systems once, add inertia outside timing, then apply the existing standalone TileLang determinant/cofactor solve to fixed systems50times. Every variant passes the same float64 oracle (max absolute displacement error5.27e-11m). Compiler-inferred layout; no hardware tuning.

|Given-system organization|1world ms|8world ms|
|---|---:|---:|
|400color dispatches, original indexed vertex order|1.332|1.974|
|50dispatches, same color-ordered index list|0.221|1.232|
|50dispatches, identity index list|0.132|0.245|
|50dispatches, direct contiguous IDs|0.108|0.223|

The two50-dispatch indexed cases have identical compiled source and launch size; changing only index order produces a5.03× eight-world difference. Indirection alone is not the whole penalty: identity-indexed/direct differs by about10%. Splitting the original index order into400color dispatches adds about0.742ms in this microbenchmark. The all-vertex cases deliberately remove color dependencies, valid only for supplied fixed matrices; they are not legal fused nonlinear VBD sweeps. Matrix/RHS input is2.536MB/8worlds and reused; this does not measure full-runtime DRAM traffic. All variants perform the same2.621M active solves. This rules out3×3 arithmetic as the explanation for tens of milliseconds and shows that ordering/organization can themselves cause large factors.

Algorithmic dependencies remain:50sweeps×8colors=400sequential color updates per world, with local proposals→complete DAT factor reduction→position publication before the next color. Independent worlds batch each phase; they do not eliminate this chain. The1ms target allows2.5µs/color including all dependent work on average, with less available after search/preparation/integration. Logical dependency boundaries do not imply a universal kernel-launch lower bound; current2000dispatches and their empty-chain timing describe the current decomposition only.

Reuse limit: native element deformation/angle changes when an earlier color moves an incident vertex (DAT can also change remote vertices). Reusing a previous nonlinear force/block unchanged changes the finite-budget iteration. Rest/topology/prior data is reusable; exact incremental deformation updates are possible in principle but must publish all affected element state and still evaluate its nonlinear response. A frozen-sweep model reduces31328enabled element geometries from113910corner evaluations, a3.64× **count ratio**, not a complete-step speedup bound; it also needs setup/reduction and off-diagonal neighbor response. Merely moving assembly into another kernel does not remove this dependency or workload.

Conclusion supported by evidence: repeated nonlinear material work plus irregular neighborhood access and the colored update chain are the work structure to address. It is unsupported to call the current30–40ms native batch an algorithmic lower bound, or to promise1ms from memory fusion alone. Prior6.432ms ideal-issue estimate holds only for its compiled instruction count; logical payload is not compulsory DRAM traffic. Default remains unchanged; performance and physical tickets remain open. Raw samples, work counts, source hashes and reproduction: [native-work-diagnosis.json](native-work-diagnosis.json). Viewer was resumed; GPU jobs ran serially, with no new counter-privilege or clock changes.

### Ordered coloring and fused pipeline design — 2026-09-25

User requests, in order:

- [x] Design ordering-friendly coloring/storage, including presorting.
- [x] Design local in-place material/assembly/solve execution to reduce data round trips.
- [x] Audit and reduce sequential dependencies; distinguish local producer requirements from full-grid barriers.

Design/prototype scope; default production path remains unchanged. Read runtime/per-color/search ownership, preserved per-color math, model coloring checks and existing fusion experiments. Native opposite bending vertices can share a color, and contacts are not included in material coloring: a naive Q overwrite during local assembly races even before DAT. The design must retain same-color snapshot semantics. Use the mathematical-algorithm-development workflow already applied in this task.

Concrete design: [ordered-color-pipeline-experiment.md](../contracts/ordered-color-pipeline-experiment.md). CPU prototype and evidence: `scripts/design_colored_pipeline.py`, [ordered-color-design-results.json](ordered-color-design-results.json). No GPU solver change or throughput claim in this design task.

Physical vertex permutation `(color, connected body, Morton rest-position key, stable ID)` preserves existing colors and has verified field/index/corner-order round trips. In logical16-vertex tiles, conservative material-neighbor position address-sector union totals: original34017, color-only35885 (+5.5%), color+body+Morton28397 (−16.5%). Own-vertex sectors6881→2837 (−58.8%), mean unique material-neighbor vertices147.0→115.5. These are CPU address coverage proxies, not actual GPU/cache/DRAM counters. This rejects the assumption that color-only sorting necessarily improves neighborhood reads.

Spatial saturation coloring followed by monotone balance repair also produces topology-valid alternatives: full material graph8colors with825–826vertices/color; triangle/tet graph7colors with943–944vertices/color and explicit snapshot bending. Existing degree-greedy full graph gives10colors. The7-color candidate's material-neighborhood address proxy is25224 (−25.8% from original). Native has9244same-color hinge rows; the7-color iteration has not been compared numerically or dynamically. It is a candidate for350rather than400color phases at50sweeps, not an adopted convergence/performance result.

Dependency correction:400ordered color phases do **not** require three global split-stage boundaries each. With B equal to every DAT endpoint, a non-B vertex has not moved before its own color and can be read from sweep reference r during that color. Read B from an immutable compact position/displacement bank and all other vertices from completed Q. Ordinary vertices then evaluate original material/contact/inertia, solve and commit Q/d in place. A workgroup owning one complete DAT component computes its colored endpoint proposals, barriers locally, min-reduces the original endpoint-specific candidate factors, barriers locally, applies all endpoints and publishes the next bank. Cross-component force reads remain immutable. Thus one color dispatch can contain both ordinary and component jobs without a grid barrier or inter-workgroup spin wait. This corrects the earlier over-broad whole-grid dependence statement while preserving the actual neighbor/version/DAT dependencies.

Native56/110/156 have205/188/608candidates,82/80/135endpoints, and one DAT component in each state. Double endpoint Q/d banks require3936/3840/6480bytes/world, plus index maps (26412bytes/world for a dense map), component descriptors/lists and existing DAT reference geometry. Minimum component-local proposal/factor arrays1312/1280/2160bytes; register/shared-resource feasibility is not established by these byte counts. GPU component construction/reuse, oversized-component execution and heterogeneous-world scheduling remain implementation work with costs to measure; the CPU construction timing is not a runtime cost estimate.

Across24native color states,120arbitrary partial-publication checks recover every color-entry Q exactly using the proposed accessor; complete writer coverage and zero pre-update displacement for current-color non-B vertices also pass. These tests establish read/write version semantics, not recomputed fused GPU force/DAT correctness. Full material/contact predicates and finite-precision factors must still pass the original component/color oracles after implementation.

For reducing inter-color dispatches further, a conservative backward dependency audit on spatial128-vertex patches gives extra active local-update work: two-color intervals1.17–1.28×, four-color1.47–1.68×, whole-sweep2.12–2.51× across the three states. Two-color maximum input halos431–598vertices; whole-sweep1031–1248. Temporal tiling therefore offers a concrete trade: one original8-color sweep could publish four two-color intervals using immutable interval input and duplicated halo computations. It is not free dependency deletion; material/contact/DAT halo work and position snapshot traffic count. Prefer evaluating two-color closure before whole-sweep fusion. No sweep search/dual/history boundary is crossed in the design.

Design sequence: validate physical permutation first against unchanged colors; implement and measure one-color local fusion with endpoint versioning/ownership; then separately evaluate7-color convergence and two-color temporal tiling. None is a new default yet. Ruff/diff checks pass; no GPU benchmark or driver changes this turn. RT4/RT5/RT7/RT8/RT9 and the1ms target stay open.

2026-09-25 user correction: “不要再做cpu验证了 没有意义”. Stop new CPU validation/proxy studies. Subsequent implementation checks must execute the TileLang GPU path against the original GPU path, including permutation restoration, all per-color states and complete50-sweep1/8world substeps with preparation/search/DAT included. Historical CPU results remain preliminary design evidence only and do not close correctness or performance tickets. Updated the experimental verification contract accordingly; no new benchmark or solver change in this correction turn.
