# Vertex coupled contact comparison — 2026-11-02

## Current status after impact correction (2026-11-02)

The earlier completion/stability claims below are historical and withdrawn.
Current source retains each admitted row and its internal lambda/omega within a
step, starts the reference internal state at zero at each integration boundary
(FBA default), and preserves native AL history. One optional complete direction
and force replacement is exposed; partial modes have been removed. It is still
an FP32 eager CPU reference, not a GPU-performance or general-production claim.
The final measurements and validation below supersede earlier late-only results.

## Historical implementation and measurements — not current acceptance

User goal: 把定位到的机制引入vertex作为对照通路来复现fba级别的稳定.
Latest direction: directly replace algorithm steps on the same problem and
continue trajectories; do not substitute another scene or one-frame audit.

Previous turn only explained a plan: no progress. This turn inspected current
sources and the completed sandwich investigation. No installed comparison
exists yet. Existing evidence is isolated FP64 script execution, not current
Vertex FP32 verification. Main runtime math still describes an obsolete
zero-force rigid curvature policy; current contact/plane contracts and source
disable it. This experiment preserves the current disabled policy.

Relevant authority: contracts/vertex-coupled-contact-experiment.md (experiment),
dual-state-local-pcg.md, pcg.md, plane-contact.md, contact-storage.md and
sandwich-fba-contact-ablation-experiment.md. Prior measured evidence remains in
records/sandwich-active-set-investigation.md. Production contracts are unchanged.

- [x] Implement actual current-source optional comparison step, FP32 only.
- [x] Cross-check contact Newton/CR against captured offline reference; numerical differences are quantified below, not claimed zero.
- [x] Preserve native history metadata and downstream DAT; RF retained for normal-only PCG, unused when the full step replaces PCG.
- [x] Continuous matched baseline / normal-only / full-direction trials.
- [x] Verify repeat stability, impact, geometry and prepare comparison video.
- [x] Report limitations and results without equating compile success to stability.

## Implemented comparison and evidence

The current source now contains `solver/coupled_contact.py`, loaded lazily only
for `SolverSettings(coupled_contact=True)`. The default solver remains unchanged.
The normal-only mode retains PCG; adding `coupled_contact_direction=True` selects
coupled direction and full physical-force writeback. For the full FB step select
`linesearch=False`: the native AL merit is not the replaced step's merit.
All new numerical work is FP32, host NumPy/SciPy reference work. No Newton import
or changed AOT kernel is required. This is not a real-time GPU implementation.

During verification a new integration bug was found: `Field.dt` is an integer
layout entry, not a scalar offset. The first draft read a 5.333332e-6 vertex mass
as dt. It was corrected to `scalars[integers[Field.dt]]`. ALL affected earlier
runs and their video are archived as INVALID under
`results/vertex-coupled-contact/invalid-dt-field/`; they are not evidence of
stability. Corrected trajectories and lifecycle checks verify actual dt=.01 in
every experimental outer. This invalidation is not hidden by overwriting the
old results.

Corrected continuous runs, 200 frames from rest, 10 ms, 5 outer; new contact step
uses 1 NSN/CR10 and the current Vertex material/inertia bulk. Existing materials,
zero-force-curvature policy, detection, penalty updates and DAT remain. Full FB
uses direct bulk solves and does not run PCG; it is NOT a same-cost comparison.

| Current-source intervention | Early / late second-difference RMS mm | Qualification |
| --- | --- | --- |
| Original AL/PCG10 + interpolated search | .014126 / .015969 | Original current-source control |
| Normal-only from frame 1 + original PCG/search | .067646 / .000341 | Transient jump around frames114–115; not complete stabilization |
| Normal-only repeat | .087376 / .001075 | Transient jump around frames106–107; not complete stabilization |
| Coupled direction + original AL history/search | 0 / 0 | INVALID stability result: 983 zero search steps, top box suspended at71.34mm |
| Full coupled direction/force, no AL search | .0000219 / .00000434 | Complete trajectory; actual impact and support maintained |
| Full coupled direction/force, independent repeat | .0000174 / .00000696 | Complete trajectory; actual impact and support maintained |
| Coupled direction + native AL history, no search | .00000284 / .015400 | Later jump returns; not equivalent to complete step |
| Original AL/PCG10, no search | .549277 / .623757 | Continued vibration, not cured by removing search |
| Original AL/direct linear solve, no search | 1.06264 / .662534 | Loses upper-box footprint; not a valid stable-sandwich result |

Early/late windows reproduce the prior diagnostic: q[90:] centered per frame,
second differences over slices[10:72] and[70:110]. These are different from the
impact window. The two complete FB runs have largest whole-run jump RMS of
.259/.605mm at impact frames11/13; they settle, rather than continuing the
mid/late-stage jumps. Do not advertise zero physical impact motion.

Both full FB runs: 1000 actual interventions; every recorded timestep=.01;
zero late DAT correction and no external line search. The top-box center falls
from80mm to18.9998mm; cloth mean height10.9999/10.9998mm. All201 frame-end geometry
checks find no cloth vertex inside either fitted box; at least24 cloth vertices
remain in the upper footprint. This does not certify continuous triangle
intersection. Maximum bulk balance residual1.53e-5 N and contact-gap recovery
identity error4.39e-8m. Fixed-point convergence is not inferred from these
linear identities.

Commands (all with OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1):

- `.venv/bin/python results/vertex-coupled-contact/run.py direction --start=1 --no-search --all-forces --tag=-complete`
- Same with `--tag=-complete-repeat` for the independent repeat.
- `PYTHONPATH=src .venv/bin/python tests/check_coupled_contact.py`: PASS cold normal analytic step, released/zero/empty contacts, circular clamp, FP32 outputs and opt-in settings.
- `.venv/bin/python results/vertex-coupled-contact/check_lifecycle.py`: PASS200 real outer writes through impact, native mesh/plane penalty metadata unchanged, FP32 candidate/warmstate, actual dt, capture rejection and reset.
- `analyze.py`: all corrected trajectories/geometry/zero search counts in summary.json; failed/suspended controls are retained separately from successful runs.

Captured266-contact cold-step comparison to the old independent FP64 FBA output:
FP32 force-relative difference2.244e-5, max force difference3.10e-4N, induced
contact-gap difference29.35um. A high-precision transcription differs1.376e-7
relatively (max1.89e-6N). Exploratory equality gates2e-5/1e-10 failed; these are
not claimed passed and no bitwise solver equivalence is claimed. Physical
continuous validation is separate. The corrected installed path's own
bulk/contact recovery identity and metadata/type checks pass. Raw values remain
in core-oracle.json.

The new evidence refines the previous FP64/direct-direction diagnosis: a normal
history patch alone is not robust on the original PCG budget. The verified
comparison replaces the coupled contact force and displacement step together.
An AL merit may reject that step; the complete FB control therefore accepts its
own candidate through ordinary DAT, without layering AL merit onto it.

- [x] Current-source optional comparison implemented; production default unchanged.
- [x] Algebra, FP32, physical units and native bookkeeping checked; offline numerical differences reported explicitly.
- [x] Continuous matched controls, successful whole-step replacement and independent repeat completed.
- [x] Geometry, impact, suspended-box controls and late DAT corrections audited.
- [x] Final corrected video inspected and completion audit recorded.

Remaining limitations are scope, not claims of production completion: host
reference cost (~27–28s for200 frames versus ~.6s original eager run; wall time,
not a profiler benchmark), no graph capture, no MPM/ABD/joints/analytic primitives,
and no claim that original AL+FB mixed states form an exact nonlinear solve.

## Completion audit

`completion_audit.py` passes for both corrected full-step runs: actual1000
interventions, dt=.01, finite201-frame trajectories, upper box actually landed,
cloth still between boxes, no frame-end vertex penetration and zero late DAT
correction. Both early and late RMS are below the previously validated
same-Vertex-bulk FBA/no-search reference (.025977/.002360mm). This comparison is
about stability, not identical trajectories, bulk factorization cost or universal
physics accuracy. Scalar analytic, empty/release, FP32 and metadata/reset tests
pass; captured FP64 differences are explicitly reported above.

Corrected `comparison.mp4`:1200×450,201 frames,6.7s confirmed by ffprobe; frame170
inspected. Left is current AL/PCG10+interpolated search; middle/right are the
complete FB/direct-bulk+CR10 step and its repeat, each from frame1. The obsolete
wrong-dt video remains only in the explicitly invalid archive.

The goal of introducing and validating a comparison path is achieved within the
requested sandwich experiment. Optimizing the host reference into a captured
GPU production kernel is a separate task; no such performance or general-scene
claim is made. The successful path is the complete coupled force/displacement
step, not the earlier normal-only patch.

## Reopened: user-observed abnormal cloth motion — 2026-11-02

Request: 布异常运动 查. Diagnosis only; no production algorithm or parameter changes.
The preceding completion claim is withdrawn pending impact validation. Late-window
RMS and frame-end nonpenetration did not establish a valid full trajectory.

- [x] Check entire stored trajectories, including impact and in-plane deformation.
- [ ] Locate the first bad step and verify its cause on captured identical input.
- [ ] Report the actual motion and the limits of the previous stability result.

Both full coupled runs have cloth neighbor-edge stretch exceeding 2.10 times
rest at frame 12; maximum DAT trial/anchor differences are 24.15 / 14.65 mm.
Original AL/search at frames 11–13 has maximum stretch 1.0122 and DAT correction
at most .0049 mm. Final horizontal cloth-center shifts are (4.70,-.85) and
(8.22,-2.85) mm in the full runs versus (-.20,.15) mm in the original.
Thus the impact transient must not be described as verified normal motion.

### Impact replay evidence

New continuous 16-frame captures use the unchanged complete-step settings
(dt=.01, 5 outer, CR10, no AL search). `diagnose_motion.py` and
`diagnose_clamp.py` only observe return locals. No production source changed.

The second capture locates the first major jump at frame11/outer4: before the
post-Newton Coulomb clamp the recovered soft displacement maximum is .528mm;
after it, 2.850mm. At frame11/outer5 it is 3.626 -> 7.938mm. At
frame12/outer2 it is .972 -> 13.665mm. The force projection affects the recovered
primal step by 13.556mm in that outer. These are within-step same-input comparisons,
not comparisons between independently drifting trajectories.

First capture, frame12/outer2 (zero-based outer56), saved complete bulk/contact
input in diagnostic-outer-56.npz:

| Linear solve of the identical contact Newton system | Before tangent clamp, max cloth step mm | After tangent clamp mm |
| --- | --- | --- |
| FP32 CR10 | 1.81953 | 15.41882 |
| Offline FP64 direct solve | 1.62948 | 15.94316 |

The direct reference only replaces the linear solve; bulk, contact geometry,
warmstart and nonlinear linearization are fixed. Increasing linear-solve
accuracy does not remove this jump. `replay_motion.py` also verifies that simply
clipping physical normal forces nonnegative does not repair this input (17.008mm).
Disabling friction on the same force output gives4.001mm; cold-start gives1.580mm.
These are diagnostic counterfactuals, not fixes or approved new algorithms.

78 contact tangents are altered by the post-Newton disk clamp. At the most
affected cloth vertex110, its displacement contribution is
(11.749,9.501,-.263)mm. Several rows have negative updated normal force, so their
candidate tangential forces (~1–2mN) are zeroed. The simultaneous coupled Newton
solution relied on these force components; projecting them independently then
recovering dx=B^-1(rhs+J^T f) creates a large collective cloth motion. Bulk force
balance still holds after this recovery, but the previously solved contact
Newton equations do not. Thus the earlier bulk-balance metric could not validate
the contact step. Normal complementarity is also not solved by one Newton step:
at outer56 the linearized normal gap minimum after the clamp is−6.708mm.
DAT truncates this already-bad trial; it is not the origin of the large candidate.

The first contact activation at frame11/outer3 has smaller incomplete normal
response; the next outer's tangent projection amplifies it. This identifies a
concrete cause of the violent in-plane impact distortion, not a proof that every
later difference or every FBA/AL distinction is explained.

| id | severity | finding | evidence | suggested action | done-status | user-action |
| --- | --- | --- | --- | --- | --- | --- |
| CC-MOTION-1 | high | Whole-step replacement was falsely accepted using late-only stability and vertex nonpenetration | Stored full runs stretch actual mesh edges to2.10/2.14 times rest at frame12; impact-motion.png | Withdraw success claim; require full impact-motion validation | done | |
| CC-MOTION-2 | high | Independent post-Newton friction projection invalidates the coupled contact step and creates a large primal jump | Same-input CR/direct replay and repeated first-impact capture above | Verify a consistent coupled update against the actual FBA step before further adoption; do not add an arbitrary displacement clamp | done | |

`impact-motion.png` shows actual accepted mesh edges at frames10/11/12/13/15,
without spatial exaggeration, with the old AL result and both saved full runs.
Red means >10% edge extension. The original page is marked failed at impact.
No production algorithm, parameters, default settings or AOT artifacts changed.
The cause of the large projection-induced jump is established; correction and
full-trajectory revalidation remain open and are not claimed complete.

User goal updated: 修正替换后的异常运动，要把替换做到生产级的正确性。
既然FBA自己解没有异常运动，替换后也不应有。 Correction is now authorized.
Next isolate original FBA Newton-state persistence and original friction update
from the radial/physical-force-reencoding adaptations; retain 10ms/5outer/CR10.

### Attribution correction during implementation

The isolated geometry-ablation harness captured `contact_newton` in an exec
namespace before installing its state/law wrapper. Consequently variants labeled
`radial-internal-frame-geometry` actually ran the ORIGINAL physical-force warmstart
core with pinned geometry. Their geometry intervention and trajectory are valid;
their internal-state/cold-start labels are invalid and withdrawn. They are NOT
proof that retaining lambda/omega or resetting Newton state fixes the motion.

The first source implementation combining pinned geometry with true persistent
internal lambda/omega and per-step reset produced late RMS .0232/.0312mm,
max impact stretch about1.075 (first run). It is retained as an ablation in
internal-state-coupled-contact.py, not adopted. To avoid confounding mechanisms,
the source correction now ONLY pins row linearization. Physical force warmstart,
radial formula, history rules and solver budget remain exactly as before.
The updated contract reflects this single change. Current-source verification
and a reverse intervention clearing pinned rows each outer are being rerun.

### Independent repeat invalidated the first row-retention result

`direction-retained-rows-repeat` reached edge ratio 1.823265 at frame 12 and
20.914 mm maximum DAT correction. The first run (1.003192) is not robust evidence
of success. CC-MOTION tickets remain open. Retaining row definitions and membership
alone is insufficient. The physical-force-to-lambda reinitialization remains an
algorithm change from FBA even with identical rows.

A clean runtime ablation now invokes the installed coupled_step and only replaces
contact_newton; it does not compile a copied coupled_step with stale globals.
`retained_state_ablation.py` carries actual lambda and omega by cached row identity,
cold-starts at the integration boundary as FBA defaults, and preserves native AL
history/writeback unchanged. Full 200-frame radial runs have maximum edge ratios
1.028209 / 1.022231 (independent repeat); the original componentwise FBA law run
has 1.040615. These are candidate correction results, pending source integration,
repeat and full-motion/geometry review. No material, dt or Newton/CR budget changed.

### Final source integration and full-motion review

Current contract and source carry the actual internal lambda/omega separately;
`physical = dt²*omega*lambda` is only an output. A scalar second-step oracle checks
continuation with a nonunit omega against its independent linear solution. The
lifecycle test checks actual input variables against the preceding step output,
new rows start at zero, rows refresh per integration step, and native AL metadata
is unchanged. Admitted rows may disappear from native publication but remain in
the coupled solve until the integration boundary; only native live keys receive
force writeback. Default AL settings and AOT are unchanged.

Two direct current-source 200-frame runs, 10ms / 5outer / CR10:

| Quantity | state-fixed | state-fixed-repeat |
| --- | --- | --- |
| Maximum actual mesh edge / rest | 1.03159455 | 1.01639968 |
| Peak frame | 12 | 14 |
| Cloth triangle / box intersections, all frame ends | 0 | 0 |
| Reversed cloth triangles | 0 | 0 |
| Minimum upper footprint vertex count | 25 | 25 |
| Last50 second-difference RMS, mm | .02214473 | .01859845 |
| Last50 relative z range, mm | .20439234 | .16642516 |
| Final cloth XY center, mm | (-.48686,.57760) | (-.77882,.17479) |
| Maximum trial-to-anchor DAT correction, mm | 7.19092 | 7.25556 |

Earlier old full replacements stretched to 2.10455 / 2.13629 and produced
24.1538 / 14.6490mm maximum DAT corrections. The corrected final source removes
that impact distortion without discarding friction or capping displacement.
The remaining raw impact correction and late movement are reported, not hidden.
The scalar/2-row algebra tests and 40-frame/200-outer lifecycle checks pass.
`corrected-comparison.mp4` shows both actual source runs beside the old failure;
`corrected-impact.png` shows true top-view mesh edges at10/12/15. Inspected frame12
and170 and the mesh panel. Intersections are discrete SAT tests, not continuous
collision certificates. This does not establish general solver convergence.

### Limits on attribution

A same-input counterfactual changes only reencoding of internal state. At frame12
outer4 the actual and reencoded candidate directions differ by .49160mm while
starting from exactly the same physical contact force, bulk and contact rows.
That proves the reencoding changes the algorithm; it does not prove that alone
explains the whole original trajectory. Isolating cross-step cold initialization
from within-step continuation also matters: one cold/reencoded run reaches
1.01490 max edge; one warm/internal run1.00452. Neither single-run result supports
a universal claim that force warmstarting is bad, or that internal-state
continuation is strictly necessary for every stable trajectory. The selected
reference uses FBA's coherent default state lifecycle, supported by two isolated
radial runs and two direct source runs, plus two original componentwise-law
controls. Both laws remove the severe distortion with this lifecycle.

No strict equality with the whole FBA solver is claimed: Vertex's material/inertia
bulk, native detection/AL metadata/DAT and the radial friction extension remain.
No FP64 runtime, extra Newton iterations, extra CR budget, damping or material
change was introduced. GPU production performance remains outside this reference.

### Ticket disposition

CC-MOTION-1 is closed: the old acceptance and page are explicitly withdrawn;
whole-impact edge and triangle checks replace the late-only audit.
CC-MOTION-2 is closed for the reported FEM/6D sandwich distortion: corrected
row/Newton-state lifecycle, direct-source repeats, independent state/law
ablations, scalar continuation oracle and runtime state/history checks passed.
The clamp exists in FBA too; it is the measured amplifier in the failed adapter,
not an assertion that FBA's clamp is intrinsically erroneous. Broader solver
convergence and performance are not inferred. No ticket is closed on late RMS
alone. `completion_audit.py` passes the two complete current-source runs and
compares their full-motion deformation against the original AL control.

## 2026-11-02 primal-space PCG experiment — open

User: replace bulk inverse + CR by ordinary Vertex primal-space PCG, changing
only the linear solve. Preserve contact equations, row/state lifecycle, materials,
DAT, timestep and force projection. First verify the primal/Schur elimination on
identical inputs, then full trajectories; explicitly report any remaining bulk
factorization used by coefficient preparation, rather than calling it pure PCG.

### User restriction: one PCG, no auxiliary solves

User: “别搞什么辅助 应该只有一个pcg”. Previous trajectory variants are
noncompliant with this requirement; their favorable results do not complete the
requested substitution. Stopped extending that experiment design. Production
coupled_contact.py has not been changed for this ablation.

Code audit: coupled_step builds free_step=B^-1 rhs and response=B^-1 J^T;
contact_newton uses both the resulting balanced gap and diag(J response) before
its Newton solve. After disk projection, coupled_step recovers displacement from
the projected force with that response. Merely moving these solves outside the
main PCG does not remove them. A current-trial FB Newton linearization with local
scaling and uncorrected post-clamp primal residual is a distinct outer update,
not a strict linear-algebra-only replacement. This task remains open; do not
claim the auxiliary-PCG tests satisfy it.

### 2026-11-02 active goal: 完成primal pcg替换

- [ ] Replace the complete selected path by one native primal PCG per outer.
- [ ] No auxiliary/global bulk solve, CR, or post-projection solve.
- [ ] Preserve authorized contact/state/material/DAT choices; record any required
  outer-iteration change instead of calling it an algebra identity.
- [ ] Verify same-coefficient primal/dual elimination including inexact residuals.
- [ ] Run the complete matched sandwich trajectory, and audit impact and late motion.

Previous goal discussion produced no implementation. Current action implements
and verifies the exactly equivalent primal Schur linear component while asking
for the unresolved outer-preparation/force-projection choice. No alternate
nonlinear method is silently substituted.

### Same-input primal Schur comparison completed (2026-11-02)

User explicitly selected: “严格只换线性求解器，先做同输入对照”. No
current-trial FB approximation, local replacement for the compliance diagonal,
or change to the original disk projection was introduced.

Implemented `primal_schur` in the opt-in reference module. It takes the frozen
B,r,J,U,D,t, calls native PCG once and recovers p=dt² lambda locally. It does not
form B^-1, solve another RHS, or globally recover/correct displacement. The
actual existing GPU BSR PCG kernel is used, RF off, cold start, 10 iterations.
The dense packing adapter is diagnostic work; there is no performance claim.

Validation:

- `PYTHONPATH=src .venv/bin/python tests/check_primal_schur.py`: PASS. Independent
  full coupled matrix solve, empty/inactive rows, exactly one solve invocation,
  and preservation of the first-equation residual for an arbitrary inexact x.
- `PYTHONPATH=src .venv/bin/python tests/check_coupled_contact.py`: PASS. Original
  FB analytic/cold/continuation/coupling/projection behavior remains unchanged.
- `results/vertex-primal-pcg/same_input.py`: full original 200-frame reference
  trajectory, samples at frames1,5,10,11,12,14,20,40,60,90,100,130,160,180,200,
  all5 outers. 74 nonempty systems (one empty system skipped), each exactly one
  native PCG call. PCG outputs are measured on copies and never fed back into
  the reference trajectory. Same captured FB U,c,h, lambda, row geometry, D.
- Offline FP64 primal/dual direct solutions: maximum relative x difference
  1.37833e-12; relative multiplier difference3.05034e-14. Source FP32 compliance
  differs from offline B^-1 construction by at most8.55835e-6 relative; report
  this rounding difference rather than claiming bit-identical elimination.
- `precision_control.py`: separately solving the three saved inputs with
  PCG200 verifies the PCG10 errors are finite-budget errors. Frame12/outer1
  max soft displacement error2.37209mm -> .000120027mm; frame180/outer1
  .221896mm -> .000324732mm. No live outer received200 iterations.

Error below is the maximum cloth-vertex displacement error per sampled system,
relative to its frozen-system direct solution. The table aggregates those
sample errors; it is NOT a measurement of cloth vibration over a new trajectory.

| Stage/statistic | CR10 (mm) | primal PCG10 (mm) |
| --- | ---: | ---: |
| Before projection, median across74 systems | .03075799 | .01376757 |
| Before projection, maximum across74 systems | 2.17516612 | 2.37209265 |
| Same original projection/recovery, median | .03946964 | .12185611 |
| Same original projection/recovery, maximum | 13.43391323 | 7.06902597 |

For the postprocessing comparison, project each method's multiplier with the
same original disk rule, recover using the same offline B inverse, and compare
to applying those identical operations to the exact multiplier. These are
explicit OFFLINE diagnostics, not hidden auxiliary solves in `primal_schur`.
The different finite-iteration errors are meaningful: CR recovery satisfies the
bulk balance while leaving contact equation error; primal PCG/local elimination
satisfies the local contact equation while leaving bulk balance error. Original
force-based recovery can amplify that residual through B^-1. Removing that
postprocessing would change the outer iteration and was not done.

Evidence: `results/vertex-primal-pcg/same-input.json`, `same-input.csv`,
`same-input-summary.json`, `same-input-manifest.json`, `precision-control.json`;
three saved full frozen inputs at frames11,12,180. Online component remainsFP32.

- [x] Verify same-coefficient elimination and inexact residual identity.
- [x] Execute requested strict same-input comparison across impact and late phase.
- [ ] End-to-end inverse-free single-PCG trajectory: not claimed or switched on.
  User selected the frozen-input comparison first; original coefficient
  preparation and original projection/recovery remain unchanged in the reference.

### Continued goal work: strict trajectory substitution

Previous goal turn made progress: an exact primal component and74 same-input
checks. Now connecting that component to an isolated trajectory, retaining the
original bulk preparation and postprocessing under the user's strict-only-linear
selection. No current-trial FB/local-compliance approximation is authorized.
Shared FB coefficient extraction is a refactor with unchanged operations;
analytic tests and captured-coefficient comparisons will guard it.

### 2026-11-02: restore native PCG RF for strict replacement

User rejects cold PCG10 as an adequate substitute for the bulk inverse. Restore
the unmodified native RF direction continuation across outers, reset only at
the integration boundary as DualStateSolve.advance does. RF stores the remaining
A-conjugate search direction, not the previous solution. Retain original FB
coefficient preparation, disk projection and response-based recovery; one PCG
call, no auxiliary PCGs, unchanged total budget10. Full200-frame test pending.

RF verification and outcome:

- `check_native_rf.py`: the actual GPU kernel agrees with an independent dense
  A-orthogonal augmented PCG oracle on five changing SPD systems; relative
  solution differences 1.94e-7 to1.15e-6. No native kernel changes.
- Strict RF10 trajectory: 38 completed frames; frame39 bulk Cholesky fails after
  deformation. 190 PCG calls, zero CR, 191 existing bulk factor attempts and380
  original bulk solves. Every frame's first PCG history is zero; subsequent
  outers continue native history. Budget10 = RF projection+9 iterations.
- `same_input_rf.py`: 999 nonempty systems across a complete, unchanged200-frame
  CR reference trajectory; RF and cold outputs never enter that trajectory.
- `same_input_bulk_precond.py`: independent full200-frame reference run,999
  paired systems, additionally compares FP32 CPU PCG10 with exact bulk inverse
  as its preconditioner. This is OFFLINE DIAGNOSTIC work, not an admissible
  inverse-free replacement. It does not imply GPU performance.

The latter run gives the following medians over per-outer maximum cloth-vertex
errors (mm). All columns share each frozen problem. The third column compares
identical disk/recovery postprocessing against applying it to the direct solution.

| Method | Raw displacement error | Recovery change BEFORE clip | Common postprocessing error |
| --- | ---: | ---: | ---: |
| Existing bulk+CR10 | .030962 | .00000210 | .045861 |
| Native coldPCG10 | .127925 | .992698 | .903220 |
| Native RFPCG10 | .187195 | 1.698543 | 1.437533 |
| Offline exact-bulk-preconditioned PCG10 | .051380 | 3.851096 | 3.623564 |

Thus restoring RF is not enough, and even improving the primal displacement
with an exact bulk preconditioner does not ensure accurate recovered forces.
The original force-based recovery changes the inexact primal iterate BEFORE
friction projection: if e=B*x-r-J^T*U*p, recovered_x-x=-B^-1*e.
`recovery-residual-identity.json` verifies this identity on frames11,12,180 to
relative errors1.24e-12,2.01e-14,5.12e-15. This isolates a measurable amplification
of finite-budget primal residual, not a change to friction or DAT. It does not
prove that changing projection order would stabilize the complete trajectory.

Evidence: `strict-increment-rf.log`, `strict-primal-10-increment-rf.json`,
`same-input-rf.json`, `same-input-bulk-precond.json`, `bulk-precond-summary.json`,
`check_native_rf.py`, `recovery-residual-identity.json` under
`results/vertex-primal-pcg/`. User's strict-only-linear scope preserved. No new
merit, projection law, damping, contact history or hidden PCG calls were added.
The end-to-end PCG10 replacement remains open; not production-default or accepted.

### Explicit linear-solution warm start

Next isolate the user's cold-start concern beyond RF: retain the previous
Newton-increment solution within a frame, solve K*dz=b-K*z_previous with one
native PCG, then return z_previous+dz. This changes only the linear solver
initial guess, not the FB point or multiplier history. Compare with/without
native RF on the same full reference trajectory. Reset both at the frame
boundary, matching current native continuation lifecycle. No outcome claimed.

Explicit previous-increment warm start completed999 paired systems. Median
postprocessing errors(mm): CR10 .07509, coldPCG10 1.26844, RFPCG10 1.94238,
previous-solutionPCG10 1.75740, previous-solution+RF 2.48052. Thus merely carrying
the last solution does not fix this measured amplification. Next offline test
minimizes the unchanged dual linear quadratic along the direction generated by
the single primal PCG. No nonlinear step/projection change; no extra PCG.

The exact scalar minimum did not materially close the error gap: paired999
systems give median postprocessing error .05191mm CR10, 1.46004mm RFPCG10,
1.40278mm RFPCG10+linear minimum. No trajectory adoption.

A separate frozen-input FP32 IC(0) probe reduced unprojected recovered error
at frame12 from .57022mm (block Jacobi) to .08214mm, and frame180 from
.07215mm to .00234mm. Test the full trajectory before drawing conclusions.
The Python IC factor cost ~10ms is not GPU performance. Existing native PCG
and production preconditioner remain unchanged.

### User correction: stop preconditioner work

User explicitly rejects targeting sufficiently accurate forces and requests no
further preconditioner experiments. The strict_ic0 diagnostic process775302 finished before the termination
command reached it; its existing session confirmed exit. No further runs will
be launched. This direction is discontinued, not a proposed
production change. No IC0/preconditioner implementation entered src. The task
is to explain motion differences under linear-solver substitution, not to
make force accuracy the acceptance objective. Do not continue IC0 or promote
its results as a solution.

### 2026-11-02: terminal clip necessity, user requested “做”

Question: does the verified coupled reference need its terminal force projection
to suppress sandwich vibration? Preserve the complete stable flow, omit only
`disk(lam, friction)`, recover using actual unclipped force, continue actual state.
Relevant contract: vertex-coupled-contact-experiment, terminal-clip ablation.
- [x] Verify actual clip implementation/units and monitor without changing baseline.
- [x] Run clipped/no-clip complete200frame trajectories and independent repeats.
- [x] Measure actual clip force corrections, geometry and motion; visualize.
- [x] Report scope precisely: this tests clip necessity with bulk response retained,
      not bulk necessity or a cheaper production replacement.
The disk clips tangential multipliers only; do not add normal clamping. Production
source/AOT unchanged; scripts and raw outputs under results/fba-clip-ablation.

Terminal-clip results: four complete200frame runs,1000core calls each,999nonempty
terminal-disk observations. Same source hashes/configuration for all four. The
observer copies raw lambda, projects a private copy for diagnostics, then either
invokes original disk on actual lambda or leaves actual lambda untouched. Return
lambda and dt²*omega*lambda verified bitwise on every nonempty call. No source/AOT
modification or extra core iteration. Script/results: results/fba-clip-ablation/.

| arm | early/late centered-height second-difference RMS mm | max edge/rest | last50 max relative-height range mm |
| --- | --- | --- | --- |
| clip | .015499/.018163 | 1.062759 | .270728 |
| clip repeat | .019746/.019447 | 1.042240 | .204277 |
| no clip | .022836/.021653 | 1.010918 | .272111 |
| no clip repeat | .025728/.018269 | 1.084436 | .267142 |

Every arm: zero frame-end triangle/box intersections, zero flipped triangles,
upper box footprint at least25cloth vertices. No trajectory failure. Both no-clip
runs retain low vibration; two-run lateRMS ranges overlap (not a formal statistical
equivalence result). Individual paths are not bitwise deterministic; independent
repeats are reported, not hidden. Baseline is comparable to previous complete
state-fixed reference; this is NOT the native PCG10 AL baseline.

Clip is active: original baseline760/1000outers have changed lambda AND physical
force; per-outer norm of physical change median2.27236e-5N,max.00199457N; largest
single-row change.00199407N. All normal changes exactly0. No-clip diagnostics
compute counterfactual clip only on copies; no implicit clamp or clipped-history
restoration. FB friction/normal branch treatment remains unchanged.

Raw force diagnostics are retained: physical cone excess max ranges.000381–
.001723N; negative normal magnitude max.002163–.009305N across four runs. These
are finite-iteration reference outputs, including the baseline, not proof of
exact complementarity. They are not repaired or used to discard data. Clip is
on internal lambda, with physical force dt²*omega*lambda; its domain is stated
precisely rather than pretending it projects physical force onto a full cone.

Conclusion limited to actual tested reference: terminal tangential clipping is
NOT necessary for its low-vibration behavior in this sandwich. This eliminates
“the terminal clip alone is what stabilizes it” as a necessary explanation here.
It does not prove bulk inverse alone is sufficient/necessary: FB coefficients,
state retention, Schur/CR and force-based recovery remain coupled and retained.
This ablation is complete; bulk-versus-whole-core causality remains open.
Video/report: results/fba-clip-ablation/index.html and comparison.mp4; numerical
summary.json includes geometry, correction amounts, all repeats and raw diagnostics.

### 2026-11-02: bulk inverse inside FBA primal PCG, user-confirmed scope

User selected “FBA 的 primal Schur PCG：保持 FB 和位移恢复，只替换预条件器”.
This authorizes this particular bulk-preconditioner experiment despite the earlier
request to stop unrelated preconditioner searches. No other preconditioner tuning.
- [x] Implement matched FP32 RF/PCG10 reference, block and exact bulk choices.
- [x] Verify block-reference recurrence against native fixed-input PCG/RF.
- [x] Complete or record failures of200frame block/bulk trajectories; repeat bulk.
- [x] Report vibration/geometry and explicit factor/application counts, not timing claims.
Contract: vertex-coupled-contact-experiment, bulk-preconditioned trajectory.
Artifacts isolated under results/bulk-primal-pcg; originalstrictdriver reused.

Bulk-preconditioned primal-PCG result: FAILED to stabilize (no production change).
The existing strict_trajectory.py increment-Schur workflow is reused. A paired
FP32 CPU RF/PCG recurrence replaces only native linear execution for both block
and bulk arms, avoiding CPU/GPU arithmetic as a confound between preconditioners.
The bulk arm reuses each outer's existing factor as M^-1; no extra factorization.
Normal FB preparation, D regularizer, lambda back-substitution, terminal disk,
response recovery, row/internal-state lifecycle and DAT remain unchanged.

Checks: native block/RF vs matched reference8frozen systems relative solution
error2.92e-7–7.17e-7. Exact-bulk contact-free residual5.14e-7. Captured FB frames
11,12,180 compared to independent SciPy9Krylov (cold RF seed consumes one budget
slot): relative differences3.52e-6,8.12e-5,1.80e-6. No manual FP64 in this test.
Full RF trajectory histories reset each frame via original strictdriver and carry
within frame. These checks validate linear implementation, not final dynamics.

| arm | complete frames | early/late RMS mm | max edge/rest | max orientation reversals |
| --- | --- | --- | --- | --- |
| complete reference CR10 (prior clip arm) | 200 | .015499/.018163 | 1.062759 | 0 |
| bulk inverse primal RF/PCG10 | 200 | 3.445936/2.456104 | 7.377521 | 40 |
| bulk inverse independent repeat | 200 | 4.295313/2.681454 | 5.730306 | 18 |
| matched block Jacobi primal RF/PCG10 | 73 | unavailable | 201.634702 | 64 |

Both bulk runs retain zero frame-end triangle/box SAT intersections but are invalid
physical trajectories due severe deformation. Top-box footprint minimum19 vs
reference25. MaxDAT displacement238.865/79.770mm. A completed200frames is not a
pass. Block arm fails frame74 with non-SPD bulk after severe deformation; no gate
or iteration budget changed. This CPU control differs from old native-GPU failure
frame39, so do not claim bitwise GPU behavior or use failure-frame difference as
preconditioner evidence. Bulk/block CPU arms share identical solver/source hashes.

Each full bulk run:1000factorizations already required by reference preparation,
2000existing bulk free/response solve calls (including multi-RHS),1000PCG,zeroCR,
11000additional preconditioner applications of that factor. Do not hide these
applications or call this an inverse-free/cheap solution. Budget10 remains RF+9.
Median relative primal linear residual .001403/.001205 on their own trajectories;
not directly comparable to CR residuals on another path.

Conclusion: adding exact-current-bulk preconditioning to this primal PCG10 path
is insufficient; both repeats fail physical acceptance. This is NOT proof that
bulk inverse is irrelevant in FBA: preconditioning does not reproduce exact bulk
elimination before finite contact iterations. The requested experiment is complete;
no successful nativePCG10 replacement or full root-cause conclusion is declared.
Artifacts: results/bulk-primal-pcg/{index.html,comparison.mp4,summary.json,run.py,
pcg.py,check.json,check-frozen.json}. Source/AOT unchanged.

### 2026-11-02: ordinary primal PCG then explicit bulk recovery

User: “普通primal pcg 求解完dual之后 再用一次bulk inverse算primal试试”.
Interpret as the previously confirmed FBA primal-Schur workflow, native ordinary
block-Jacobi RF/PCG10. Restore ordinary preconditioner, retain dual and clip, then
explicitly solve B*dx=r+J.T*f with existing factor. Previously used response form
already performs this algebraically; verify rather than presenting as a new step.
- [ ] Native PCG10, no bulk preconditioner, explicit recovery implementation.
- [ ] Same-input response/explicit recovery identity and actual force consistency.
- [ ] Matched full trajectories or honest failures, explicit repeat and visualization.
Artifacts: results/primal-bulk-recovery. No production/AOT modifications.

### 2026-11-02: same-input primal/dual Schur outputs

User steered the explicit-recovery experiment to “对比primal 和dual schur算出来的解的区别”.
Continue the existing same-input method, fresh outputs on current source and stable
reference trajectory. No independent-trajectory comparison used to infer linear
solver error. Offline FP64 direct oracle retains prior user permission.
- [x] Check direct primal/dual agreement for same coefficients.
- [x] Compare native primal RF10, bulk-preconditioned RF10, original dual CR10.
- [x] Separate raw displacement/force from clip and recovery effects; verify identity.
- [x] Report raw quantities, multiple frames and aggregate, preserve reference motion.
Artifacts: results/primal-dual-schur. No production changes.

Completed: 200 common reference frames, 999 contact outers. All shadow solves
use the same actual coefficients and do not alter the reference trajectory.
Direct FP64 primal/dual oracle maximum relative displacement difference
9.0654e-12, multiplier difference 4.5668e-14. Online solvers remain FP32.

Median per-outer maximum cloth-vertex errors (mm):
| solver | raw displacement error | preclip bulk recovery movement | error after common clip/recovery |
| --- | --- | --- | --- |
| dual CR10 | .032207 | .000002226 | .040381 |
| native primal RF/PCG10 | .190574 | 1.719070 | 1.563818 |
| primal RF/PCG10, bulk preconditioner | .081715 | 6.172850 | 5.665944 |

RF/PCG10 means one RF seed plus nine Krylov updates. These are same-input
linear-step errors, NOT temporal vibration amplitudes. Postprojection error uses
an oracle subjected to the identical projection and recovery. Before projection,
recovered_x-x=-B^-1*(B*x-r-J.T*f), verified to 2.56e-15 m. Dual elimination
preserves bulk equilibrium; primal back-substitution preserves the contact linear
row while leaving a bulk residual. Applying bulk recovery to that residual changes
the primal output substantially even without clip. This explains the measured
finite-step difference, not all nonlinear trajectory vibration. A scalar force
error alone is insufficient: ordinary primal median max force error .00811 N is
smaller than CR's .01736 N despite much worse recovered displacement.
Report: results/primal-dual-schur/index.html; machine results summary.json and
same-input.json; comparison.png; actual captured systems frames 11,12,180.

Explicit-recovery trajectory follow-up also finished: ordinary native primal PCG
with response recovery completed 53 frames, explicit bulk solve completed 51,
explicit repeat 89; each subsequently failed bulk Cholesky after degeneration.
Thus none is a successful trajectory. Same-input recovery expressions agree to
median 2.44e-5–3.16e-5 mm but diverge strongly after degeneration; no claim of
bitwise equivalence. Latest user request redirected presentation to same-input
Schur analysis, so no additional failed-trajectory video was produced.

### 2026-11-02: user requests primal CR
- [x] Implement isolated FP32 primal CR; verify recurrence on small SPD matrices.
- [x] Compare all 200 common frames, shared RF seed/block inverse and cold diagonal control.
- [x] Report raw and recovered outputs with actual initialization/budget.
Contract: contracts/vertex-coupled-contact-experiment.md. Algebra: existing
primal_schur coupled equations, tests/check_primal_schur.py. No production edits.

Completed 200 frames / 999 paired contact outers. Production and AOT unchanged.
FP32 CR small-SPD checks including nonzero initial seeds agree with direct solves
within 4.32e-7 relative. Direct primal/dual oracle discrepancy 9.07e-12; recovery
identity discrepancy 1.11e-15 m. Main seeded CR uses the SAME incoming native RF
seed and block inverse, but not subsequent PCG RF direction deflation; it is not
a claim of identical RF recurrence. Diagonal cold CR is a separate control.

Median max-vertex errors across outers (mm):
| method | raw error | preclip recovery movement | after common clip/recovery error |
| --- | --- | --- | --- |
| dual CR10 | .032484 | .000002198 | .042200 |
| native primal RF/PCG10 | .188442 | 1.698585 | 1.528693 |
| primal block CR, same RF seed +9 | .217015 | 1.865456 | 1.608661 |
| primal diagonal cold CR10 | .182283 | 1.689954 | 1.499171 |

Median bulk residual norm: PCG .015479, seeded CR .008600; reducing this scalar
norm did not improve bulk-recovered displacement. Most calls exhaust budget:
seeded CR 984/999 use all9; diagonal CR985/999 use all10. Other calls stop by
unchanged CR residual/curvature rules, counts in stops.txt. Compare numbers
within this fresh common trajectory, not against prior independent runs.
Conclusion: CR alone is insufficient on these inputs/budget. No claim of a
stabilized nonlinear trajectory or complete vibration causality. No tuning or
new preconditioner search. Artifacts results/primal-cr/{index.html,summary.json,
same-input.json,comparison.png,run.py,cr.py,stops.txt}.

### 2026-11-02: explain primal/dual finite-solve discrepancy
- [x] Inspect saved identical systems (impact and late frames), no new trajectory changes.
- [x] Measure preconditioned spectra, primal error amplification through dual back-substitution/recovery, and FP32 assembly floor.
- [x] Separate observed numerical mechanism from claims about full vibration causality.
Use existing experimental contract and coupled equations. Offline FP64 diagnostics
only, as previously authorized. No new preconditioner or production algorithm.

Completed offline analysis on six saved systems (two runs, frames11,12,180).
Block-preconditioned primal condition numbers1112–1218; diagonal dual220–493.
Exact-bulk-preconditioned primal has the same non-unit eigenvalues as D-scaled
dual, verified spectrally. Thus conditioning alone does not explain all differences.
For A=UJ,C=A.T D^-1 A and primal error e, exact local back-substitution then
bulk recovery produces error -B^-1 C e before clip. Generalized Cv=lambda Bv
modes multiply errors by -lambda. Largest lambda219.57–492.25. For native PCG
captures, lambda>1 modes account for95.4–99.7% of predicted recovered squared
B-norm. Old same-input frame180: top10 amplification modes go from0.934% of raw
error energy to60.159% after recovery. Raw/recovered max-vertex errors mm:
ordinary PCG .162437/.305971, bulk PCG .051529/.356236, dual CR .022607/.022609.
For actual primal back-substitution, rounding correction to this error formula
is at most .000073mm across the six captures; do not apply the contact-exact error
identity to dual CR, which leaves a contact equation residual.

Offline controlled matrices I+F.T F and I+F F.T, F=D^-1/2 A L^-T, B=L L.T:
CR10 on both, zero increment, FP64 (no RF or FP32 confound). Five of six inputs
favor dual after recovery; one favors primal. Oldframe180 primal raw .012783mm,
recovered .075353mm, dual .016261mm. Same spectrum does not give same finite
Krylov output: RHS F.T g vs g and residual norms differ, and primal recovery
applies -F.T F to its error. No universal dual superiority claim.

FP64 direct solve of FP32-assembled primal matrix/RHS leaves recovered errors
1.76e-6–1.64e-5 mm. FP32 assembly rounding is not the leading finite-solver error
on these captures. This diagnoses linear output discrepancy, not a unique proof
of nonlinear vibration cause. No production edits, parameter changes, new
preconditioner or trajectory reruns. Artifact results/primal-dual-explanation/
contains analysis.json, matched.json, scripts, plot and index.html.

### 2026-11-02: no-final-recovery vibration test
- [x] Preserve total primal displacement, verify increment/base handling.
- [x] Run native RF/PCG10 no-recovery and repeat, matched recovery control.
- [x] Audit full motion and vibration; render actual trajectories, report failures.
Experimental contract: vertex-coupled-contact-experiment.md; no production edits.

Completed the requested trajectory experiment; physical result FAILS stability.
Two native RF/PCG10 no-recovery runs complete200frames. Final50frame relative-z
second-difference RMS .867075/.607066mm; prior complete dualCR10 reference measured
with the SAME window .018530mm. Max edge/rest3.0838/2.2734 vs1.06276, up to2
reversed triangles vs0. Late relative-height range8.002/6.515mm vs.271mm. Zero
frame-end triangle-box SAT intersections does not rescue invalid deformation.
Fresh matched recovery control completes28frames then fails bulk Cholesky during
frame29, max edge/rest10.07. No late metric for the incomplete control.

Each completed run1000nativePCG,0CR,1000existingbulkfactorizations,2000bulkprep
solve calls (including multi-RHS); final force-based recovery not used. Existing
FB prep still uses bulk response, so no inverse-free claim. Base+increment verified
on three saved systems with offline direct oracle, max8.3e-9m component difference.
Reference video uses the previously recorded complete dual-CR trajectory, explicitly
labeled. Full synchronized video, static frames, common-window audit, controls,
source and logs: results/primal-no-recovery/. No parameter changes or AOT edits.
Conclusion: avoiding postclip recovery alone does not remove vibration; both
independent runs remain abnormal. Full underlying vibration diagnosis stays open.

### 2026-11-02: locate severe no-recovery primal motion
- [x] Locate first frame/outer and inspect actual primal, force and DAT outputs.
- [x] Compare direct primal and dual reference on the SAME inputs; check implementation/base/RF and force projection.
- [x] Validate identified mechanism with isolated intervention and report evidence.
Initial archived motion audit: no-recovery frame11 cloth max motion18.85mm vs
reference .269mm; max edge/rest2.209 vs1.004. This is an impact-onset error, not
only late accumulation. No production changes authorized.

Located and validated an increment/base initialization problem in the prior
finite-budget primal replacement. On fresh native trajectory frame11 outer4,
base recomputed with current FB omega / old lambda grows from .269mm (prior omega)
to7.678mm; native proposal1.506mm, identical-input direct .183mm. Outer5 base
153.841mm (free1.109mm, old-multiplier response154.818mm), native proposal61.764mm,
direct1.498mm, shadowdual1.366mm. DAT then accepts9.669mm and leaves53.607mm
trial/anchor separation: abnormal proposal precedes DAT. These are vector maxima,
not scalars whose maxima can be arithmetically subtracted.

Independent CPU RF recurrence reproduces the bad correction. Frame11outer5 CPU
vs native difference .000090mm, native replay .000002mm. Same K, same incoming
RF seed, same RF+9 budget with TOTAL-displacement RHS instead of correction:
error61.42464 -> .45675mm. Outer4 error1.56742 -> .01357mm. Exact total/correction
solutions agree; total-RHS rounding floor below1e-6mm on all10captured systems.
Thus this is finite-iteration initialization, not an algebraic sign/offset mistake
or GPU packing/reduction fault at the tested inputs. Previous spectral/recovery
analysis omitted this decisive initialization effect; do not infer primal Schur
is intrinsically unsuitable from the old replacement's failure.

Full200frame interventions, sameFB/clip/DAT/materials10ms5outer, no final recovery:
| path | late second-difference RMS mm | max edge/rest | max reversed triangles |
| --- | --- | --- | --- |
| prior complete dualCR10 reference | .018530 | 1.06276 | 0 |
| fresh increment nativeRF/PCG10 | 1.021273 | 2.47843 | 3 |
| direct primal FP32 Cholesky | .017240 | 1.00196 | 0 |
| total primal nativeRF/PCG10 | .029530 | 1.00572 | 0 |
| total primal independent repeat | .031508 | 1.00638 | 0 |
All zero sampled frame-end triangle/box intersections. Total-primal top-footprint
minimum25 vs reference25; late relative-height range .201/.260mm vs reference.271.
Final50frame metric excludes common vertical motion and is not amplitude. Direct
mode has1000directprimal solves and0PCG, corrected inherited counter labels in
its result. Shadow same-input direct/dual solves do not drive native/total runs.

Total trajectory assembles t=h-U*gap+D*(dt²*oldlambda), solves K*x=r+A.T D^-1*t,
recovers total p locally; no additional base. PCG RF uses total-displacement
history and same frame resets. All actual iterations remainFP32; offline
FP64 direct oracles only. No new preconditioner or iteration tuning. Existing
FB bulk prep remains; no performance/inverse-free claim. Changes are isolated
under results/primal-motion-debug; production unchanged. Video and report include
bad/total/reference motion and precise initial/base math. Severe replacement
motion is substantially fixed in this experiment; residual .03mm vs .0185mm and
original AL vibration causality remain separate unresolved questions.

### 2026-11-02: implement primal contact without bulk inverse
- [x] Implement state-local FB coefficients and primal contact step using only diagonal inverses plus one PCG.
- [x] Verify shared dual behavior, frozen coupled equations, FP32 and zero global bulk solves.
- [x] Run full sandwich and repeat, audit and show actual vibration.
Authorized contract: vertex-coupled-contact-experiment.md. Current state/scaling
changes must be disclosed; exact bulk compliance is not computed by local scaling.

Implementation: shared fb_at_state, primal_contact and a contact_direction hook
in the opt-in coupled_contact experiment. The ordinary AL default and dual
reference remain unchanged. Primal emits its single native RF/PCG10 displacement
and locally back-substitutes/project forces; no equilibrium preparation/recovery.
No additional preconditioner, iteration/penalty tuning, changed history or DAT.

Verification commands (all with OPENBLAS/OMP/MKL_NUM_THREADS=1):
`PYTHONPATH=src .venv/bin/python tests/check_coupled_contact.py`,
`tests/check_primal_schur.py`, `tests/check_primal_contact.py`, and
`tests/check_coupled_contact_lifecycle.py` all pass. Frozen full coupled oracle
is offline FP64; tested assembly and actual trajectories are FP32. The contact
oracle accounts for terminal clip without claiming it preserves both equations.
Lifecycle checked 200 outers, 35091 changed live geometries, 492 late contact
births and 493 retained-but-absent row occurrences; history/reset unchanged.

`results/primal-no-bulk/run.py` and `--tag repeat`: each completes 200 frames /
1000 outers, 1000 native PCG calls, zero bulk factor/solve/CR calls. Throwing
guards replace all three reference operations. Only 123000 PCG local3x3/6x6
inverse calls remain per run (123 blocks x1000). Frame resets and RF+9 match
the prior total-primal control. Total host experiment elapsed19.17/19.19seconds
is not a production GPU timing measurement.

| path | last50frame second-difference RMS mm | relative-height range mm | max edge/rest |
| --- | --- | --- | --- |
| archived dualCR10/bulk | .018530 | .270728 | 1.062759 |
| archived total-primalPCG10/bulk-prepared | .029530 | .201372 | 1.005717 |
| current-state primalPCG10, no bulk | .00008328 | .002764 | 1.000336 |
| independent no-bulk repeat | .00011986 | .003204 | 1.000468 |

All four: zero sampled frame-end triangle/box intersections, zero reversed
triangles, minimum25clothvertices in upper footprint. New upper box center falls
80->18.997mm; mean cloth19.5->10.997mm. Minimum geometric lower separation
.48834/.48770mm versus .5mm contact radius; do not claim exact complementarity
or a continuously certified collision-free trajectory. Metric is relative-height
second difference RMS, not amplitude. Full video/report in
results/primal-no-bulk/index.html shows archived dual/prepared/new side by side.

The no-bulk experiment is substantially quieter here, but it changes BOTH
FB evaluation point and row scaling from the previous bulk-prepared path.
It is not evidence isolating one of those causes and not production adoption.
Original AL vibration diagnosis remains distinct from completion of this request.

### 2026-11-02: migrate stability into the native Vertex path
- [x] Separate contact-law contributions from native scheduling and identify the minimal migration boundary.
- [x] Test inverse-free FB on live native contact geometry, then native force warmstart, at unchanged 5x10 budget.
- [x] Compare with original AL and stable retained-row reference; report whether FB itself or lifecycle changes remain unresolved.
- [x] Implement and validate the feasible migration increment; explicitly distinguish experimental host preparation from native production completion.
No production default change or broad superiority claim follows from the prior
quiet trajectory. Relevant references: coupled-contact experiment, response.py,
dual-state-local-pcg contract and native BSR contact assembly. This ticket remains
open until an actual production integration and its required validation exist.

Implementation increment: extracted row admission (reference behavior unchanged)
and primal_contact_coefficients in the experimental source. Local Schur curvature
w²/D and RHS w*t/D reproduce the full coupled matrix and vector (added FP32 row
assembly identity test). Native migration oracle in results/fb-native-lifecycle
uses current native keys/geometry each outer; removed keys leave immediately.
Live preserves chart state for surviving keys; warm additionally initializes new
keys from native force; history initializes EVERY row from current native
transported force, omega=1, lambda=force/dt². That last variant has no continued
independent FB multiplier state; native force transport/warmstart remains active.

Native-layout variant transfers contact increments into the installed BSR
coefficients, then invokes the actual solver.pcg.solve with its original RF,
partition and preconditioner. First naive full-block transfer failed immediately
because material coefficients are aliased; saved packing-failure.json/log. The
corrected transfer preserves aliased material coefficients and writes contact
increments through suitable storage, auditing the assembled operator. Repeat max
absolute coefficient error0.5, normalized by largest matrix entry8.05e-8 (FP32
rounding scale). It retains native material accumulation asymmetry rather than
pretending bitwise equivalence to the symmetrized host oracle. No tolerance or
penalty of the actual simulation is changed by this transfer audit.

All runs200frames, dt10ms,5outer, RF+9PCG. One PCG/outer, zero bulk factor/solve/CR.
The two installed-layout history runs also perform no final displacement recovery.
Fresh original AL controls include interpolated search and no search separately.
| variant | last50frame second-difference RMS mm | relative-height range mm | max edge/rest |
| --- | --- | --- | --- |
| original AL, no search | .674452 | 3.985969 | 1.795674 |
| original AL, interpolated search | .015371 | .364775 | 1.137946 |
| FB live geometry | .00016366 | .005671 | 1.000818 |
| FB live plus new-key native warmstart | .0000005422 | .000008266 | 1.000296 |
| FB native force every outer + installed BSR/PCG | .0000004045 | .000008351 | 1.000366 |
| same independent repeat | .0000004111 | .000008205 | 1.000192 |
| native FB plus physical-force projection | .0000004284 | .000008397 | 1.000235 |
All above have zero reversed triangles and zero sampled frame-end triangle/box
intersections, minimum25vertices under upper footprint. These figures are not
proof of continuous collision freedom or exact converged implicit Euler.

Force audit found inherited internal-lambda clipping does NOT guarantee output
force admissibility: max negative normal .0112702N at frame13outer1, friction
excess .000113323N at frame13outer2. This is a finite-step issue, so the unprojected
quiet result alone is not production acceptance. Added explicit actual-force
normal clamp and Coulomb-disk projection (same one-PCG trajectory, no recovery).
The projected run remains quiet; negative normal0, friction excess4.66e-10N
(FP32 rounding). Its minimum geometric lower gap .49961mm versus .5mm radius.
Projection changes equilibrium residual, which is carried to the next outer;
it is not claimed to solve the preprojection coupled linear system exactly.

The original AL update and FB local residual/scaling/tangential update differ;
these results do not isolate normal FB alone. They establish that neither frozen
contact rows, discarded native force history nor bulk inverse is required for
quiet motion in this scene. FB is a promising finite-budget migration candidate,
not a blanket superiority theorem over AL.

Tests check_primal_contact, check_coupled_contact and check_coupled_contact_lifecycle
pass after the admission/coefficient refactor; lifecycle200outers with34700changed
live rows,535latebirths,664retainedabsent occurrences. Reference lifecycle unchanged.

Remaining production work (open): implement local GPU row response and recovery,
reuse material/bulk diagonal without host extraction or duplicate AL assembly,
then cover production scene/types and compatible globalization. The prototype
still does CPU dense preparation/transfer; its ~51s trajectory is NOT production
performance. Native default AL has not been changed. Video/report:
results/fb-native-lifecycle/index.html.

### 2026-11-02: min-map comparison requested by user
- [x] Replace normal FB by min-map under identical remaining update/lifecycle.
- [x] Verify Schur/AL local algebra, inspect remaining coefficient differences.
- [x] Complete sandwich trajectories/repeat and report what is actually isolated.
Correction: native AL already couples force changes into its primal Schur matrix.
The earlier explanation that AL holds contact force fixed while FB couples force
and displacement is withdrawn. Both eliminate contact response into the primal
system. Prior trajectory evidence alone does not identify the normal NCP function.
Experimental scope is documented in the coupled-contact contract; no default change.

Isolated implementation in results/fb-native-lifecycle/minmap.py/run.py; production
source unchanged. Normal-only min-map (gap branch at equality); radial tangent
law, original1% regularizer, physical force projection and live native history
retained. Two200frame runs,1000nativePCG each, zero bulk factor/solve/CR; original
BSR/RF/DAT. Same model10ms5x10. Checks pass: branch finite differences, unchanged
tangent coefficients, active normal Schur matrix/RHS/recovery equal AL with
rho=1/(.01s). Equality requires matching branch/stiffness/intercept; no assertion
of identical entire nonlinear iteration or full Coulomb projection Jacobian.

| normal law | final50 relative-height range mm | second-difference RMS mm | max edge/rest |
| --- | --- | --- | --- |
| projected | 8.39729693e-06 | 4.28356944e-07 | 1.00023483 |
| projected-repeat | 1.02753358e-05 | 4.11876025e-07 | 1.00023004 |
| minmap | 0.000144578209 | 8.65775074e-07 | 1.00028053 |
| minmap-repeat | 8.4896595e-06 | 4.30738886e-07 | 1.00028184 |
| al-normal | 2.12526535 | 0.00660109951 | 1.15831579 |

All listed zero reversed triangles and zero sampled frame-end triangle/box
intersections; at least25vertices under upper footprint. Normal forces nonnegative
by physical projection. Late min-map DAT discrepancy zero. Range includes slow
drift; second difference is not amplitude. First min-map branch mismatch versus
AL using its implied rho:1006/250504rows (0.40%); late median active rho/native-k
.790403. This does not isolate penalty as the cause.

Follow-up al-normal restores the EXACT native normal intercept/curvature from
published rows, including current penalty/episode/offset/damping, but retains
experimental radial tangents and local force backsub/projection. Initial D=1/H
representation overflowed for subnormal episode curvature late in trajectory;
archive al-normal-reciprocal-overflow is NOT used as the final comparison. Fixed
experimental transfer by directly publishing H and force, with no reciprocal
in assembly; separate zero/subnormal-curvature FP32 row-assembly/one-solve test
passes. Complete rerun has no warnings or failed diagnostics. This arm still has
substantial motion (range2.125mm,RMS.00660mm); it is not a successful replacement.

Conclusion: normal FB is not necessary for quiet motion. Native AL already has
primal Schur coupling; on matched active branches min-map and AL agree
algebraically. Restoring actual native AL normal rows changes the trajectory
substantially, so the native normal assembly block matters within this common
workflow. Which of its coefficient/branch/offset/episode details is responsible
remains unresolved; the test does not establish FB superiority or identical
complete AL/min-map updates. No production migration/default change. Video/report:
results/fb-native-lifecycle/minmap.html and minmap-comparison.mp4.

### 2026-11-02: isolate native normal assembly differences
- [x] Verify native normal row reconstruction against actual published inputs.
- [x] Separate branch, penalty, conditional offset, episode and damping effects using matched coefficient interventions.
- [x] Run complete informative trajectories and decisive repeats; report the isolated cause and remaining limits.
User accepted the proposed diagnosis with “do”. Production defaults remain unchanged.

Eleven full200frame diagnostic trajectories completed in results/fb-native-lifecycle,
normal_detail variants. Same10ms5x10, native BSR/PCG/RF, physical force projection,
live native geometry/history, DAT, experimental radial friction. No production
source/default changes. All1000PCG per run, zero bulk factor/solve/CR, finite
contact diagnostics. No damping trajectory needed: eta=0 on every observed row.

Native reconstruction compared with actual published normal rows: max force
error1.42e-5N in initial diagnostics; matching-branch curvature relative error
~3.2e-7. Some near-zero raw-force rows choose different FP32 branches (up to5
rows/outer, raw margins below2.9e-6N); no bitwise trajectory equivalence claim.
Both actual native-row transfer and reconstructed formula produce abnormal motion.

| normal intervention | last50 second-difference RMS mm | relative-height range mm | max edge/rest |
| --- | --- | --- | --- |
| detail-minmap | 8.23297948e-07 | 4.85750146e-05 | 1.00031596 |
| detail-branch | 4.72839022e-07 | 6.61162059e-05 | 1.00060457 |
| detail-stiffness | 0.000759712384 | 0.0559152142 | 1.02971225 |
| detail-gap | 0.00634966728 | 0.203929295 | 1.00040063 |
| detail-episode | 8.1829976e-07 | 0.000290534159 | 1.00031319 |
| detail-native | 0.0363940372 | 5.31068045 | 1.29304911 |
| detail-native-continuous | 0.0112632392 | 0.396896054 | 1.15077178 |
| detail-native-scaled | 0.000124309795 | 0.00368832218 | 1.00037048 |
| detail-native-scaled-repeat | 1.74014083e-05 | 0.0881287231 | 1.00043912 |
| detail-native-both | 0.00217791639 | 0.0258800535 | 1.00060019 |
| detail-native-both-repeat | 8.9371967e-07 | 0.000838144136 | 1.00052277 |

All zero sampled frame-end triangle/box intersections and min25clothvertices in
upper footprint. Native reconstructed control has1reversedtriangle; scaling and
combined arms0. Scaling repeat min geometric lower gap.179806mm (still positive,
but not .5mm radius separation); no exact complementarity claim. RMS is not
amplitude and range includes slow drift. Do not hide repeat variability.

Findings: replacing only positive-force branch or episode in min-map remains
quiet; native stiffness and conditional gap each increase motion. Reverse test
from reconstructed native normal response: replace only stiffness by the SAME
existing local rho=1/(.01*J diag(B)^-1 J.T), preserving native positive-force branch,
conditional offset and episode. RMS .036394 -> .00012431 / .00001740mm (repeat).
Ranges .003688/.088129mm differ, so not identical trajectories or no drift.
Combined continuous-gap/local-rho RMS .002178 / .000000894mm; the changes interact
and are not reliably additive. This does not establish a universal new penalty
or FB superiority. It establishes a large finite-budget normal stiffness-policy
effect within the common experimental update. Full original AL friction and
post-solve multiplier law are NOT yet tested with this change.

Conditional-offset formula is discontinuous at depth0 for positive prior offset:
outer force limit episode*max(Fold,0), inner limit episode*max(Fold-k*offset,0).
Actual cloth-row parameters from combined frame11outer4: Fold.006487223N,
k1600.01794N/m, offset4.406307um. Same-input boundary evaluation at depth +/-1nm
returns .006485623N /0 for native and0/0 for continuous gap. This is a frozen-law
boundary check, NOT an observed trajectory jump at that outer (actual depth9.179um).
Artifact normal-boundary-check.json. Offset alone does not remove vibration.

No tuning search, extra iterations or preconditioner changes. Scaling uses the
existing1% regularizer; cloth rho/native-k range .211–1.683 and late median of
per-outer medians .797 in scaling repeat. This is not merely changing1600 to a
single constant. Compressed new per-outer JSON losslessly with byte equality
checks to preserve evidence under low disk space. Full table/video and limits:
results/fb-native-lifecycle/normal-details.html. Production integration and a
unique explanation for all remaining motion remain open.

### 2026-11-02: full native AL stiffness test
User: “先试试刚度”.
- [x] Verify native projected-force/curvature and endpoint reconstruction (limits below).
- [x] Run original, normal-only stiffness, shared-penalty stiffness, 5x10/200frames.
- [x] Repeat normal-only result; audit full trajectories and visualize.
Only experimental host intervention; production source/default unchanged.

Full native AL stiffness outcome:
- [x] Native-law read-only control:200frames/1000outers. Max published force
  reconstruction error7.43e-6N; endpoint7.47e-6N; H exactly reconstructed on this run.
- [x] Corrected v2 normal-only and independent repeat:200frames/1000PCG each,
  no FB calls/bulk solves/force back-substitution. Endpoint oracle errors
  7.42e-6/7.41e-6N; max BSR normalized publication error2.59e-9.
- [x] Whole-trajectory audit and actual-scale video completed.

Important diagnostic repair: v1 subtracted host-reconstructed H from native BSR.
Near zero force, FP32 branch differences can leave a full unwanted native row.
V2 subtracts the ACTUAL published native force/H before adding the chosen AL law.
Endpoint force is evaluated by nonlinear AL projection at actual updated trial,
using history supports; no affine force recovery. V1 artifacts are preserved,
explicitly superseded for causal attribution (native-stiffness-v1-note.txt).
V2 reconstructed control uses native penalty through the same host publication and
endpoint interface. It is mathematically the native law, not bitwise GPU equality.

| valid comparison | late second-difference RMS mm | late relative-height range mm | max edge/rest | reversed triangles max |
| --- | --- | --- | --- | --- |
| original native AL / read-only observer | .67445151 | 3.98596885 | 1.7956744 |0|
| same-law host control v2 | .81857354 | 6.80181794 | 1.8324847 |0|
| normal-only stiffness v2 | .73748232 | 4.34178779 | 1.9964442 |1|
| normal-only stiffness v2 repeat | .66895202 | 6.09455973 | 1.8288570 |1|

All200frames,10ms,5outer,RF+9PCG, no line search. Same native Coulomb force law,
original tangential penalty, native episode and penalty-growth formulas, DAT and
history lifetime. RHS, curvature and nonlinear endpoint normal force all use the
changed normal coefficient. No new tuning or inertia/material changes. All four
have zero sampled frame-end triangle/box intersections; normal-only remains an
unsuccessful stabilization and even has local triangle reversals. Do not call it
production-ready or a successful cure. The motion metric is not amplitude.

The optional shared-normal/tangent-penalty v2 arm also remains unquiet (.72574988
RMS,6.52557851mm range). It encountered a .0390401N native-versus-host endpoint
mismatch at outer45 for a row with depth=-1.746e-10m: conditional offset chooses
a different side at the FP32 boundary (old normal force .0390359N, native zero).
This is the previously documented discontinuous offset law, not proof of a new
force update. Therefore this arm is not used as clean quantitative stiffness-only
evidence. The two primary normal-only runs have only micro-newton endpoint error.
Near-zero curvature branch disagreements remain observable in the host oracle;
actual native rows are removed exactly by construction in v2. Reconstructed
control accounts for the experimental interface; bitwise trajectory identity is
not claimed. No production source/AOT/default was edited in this task.

Conclusion: the previous local-scale stiffness substitution is NOT sufficient to
stabilize the complete native AL workflow at5x10. Its success with radial friction
and local force recovery does not establish stiffness as the unique root cause.
No conclusion yet distinguishes the native tangential law from nonlinear endpoint
update. The overall sandwich root-cause/migration ticket remains open.
Evidence: results/fb-native-lifecycle/native-stiffness.html,
native-stiffness-audit.json, native-stiffness-v2-*.{json,npz}, gzipped outer logs,
native_stiffness.py, native-stiffness-comparison.mp4.

### 2026-11-02: requested tangent/update ablation
- [x] Four-way comparison: AL/radial tangent assembly × AL endpoint/linear force update.
- [x] Same-input update candidates and radial row algebra checks; native endpoint oracle.
- [x] Full200frame5x10 runs, AL/linear repeat, component splits, geometry and video.
Common normal stiffness/local scale, native penalty bookkeeping and episode rule.
No production adoption, no new preconditioner or parameter tuning.


Cross ablation results, all200frames,1000nativePCG/arm,dt10ms5outer/RF+9,
FP32, no search, no bulk solve or primal recovery. Actual native rows removed
before host row publication; no reconstruction-subtraction flaw from v1.
Same local-scale normal coefficient except explicit original-penalty follow-up.
Native penalty bookkeeping is unmodified in every arm; episode is selected-force
based. The common policy intentionally matches the prior stable hybrid, differing
from the prior stiffness experiment's substituted-force penalty growth.

| tangent assembly | force update | late RMS mm | late range mm | max edge/rest |
| --- | --- | --- | --- | --- |
| AL | nonlinear endpoint | .675287236 | 3.74282248 | 1.38069548 |
| radial | nonlinear endpoint | .536316949 | 2.56733854 | 1.67662088 |
| AL | linear | .000424097 | .01484263 | 1.03326027 |
| AL | linear, repeat | .0000501194 | .00402515 | 1.01353697 |
| radial | linear | .00000087697 | .00069446 | 1.00026339 |
| AL, original normal penalty | linear | .015217189 | .31441007 | 1.14861898 |
| AL | normal-only linear | .001217035 | .02250767 | 1.00149003 |
| AL | tangent-only linear | .742546740 | 6.41267091 | 1.64644030 |

All zero sampled frame-end triangle/box intersections and reversed triangles.
All minimum upper-footprint counts25 except tangent-only23. Minimum actual lower
gap for AL/linear .12608mm, repeat .03924mm, normal-only .39868mm, radial/linear
.48538mm; radius .5mm. Quiet does not mean exact radius complementarity. Full
force-update repeat is independent; component splits/original-penalty follow-up
are single runs, not repeated statistical estimates.

Same-input endpoint and linear candidates are computed on every outer before
selection. Actual radial backsub identity is checked per outer. Native endpoint
reconstruction includes near-depth-zero conditional-offset rounding differences;
see cross-evidence.json and per-outer witnesses. Neither exact bitwise trajectory
matching nor linear-system equilibrium after the final force projection is claimed.
BSR normalized error below3e-9. Production source/AOT/default unchanged.

Supported inference: under this matched finite-budget workflow, tangent assembly
alone is insufficient; force update is decisive, and normal-only recovery captures
most of the improvement while tangent-only does not. Original stiffness plus
linear force recovery improves but retains more movement; combining local normal
scale with this update is markedly stronger. This locates the impactful algorithm
step without establishing which of its frozen branch, conditional offset and
normal episode-weighting differences is individually causal. It does NOT prove
AL intrinsically unstable or every FBA ingredient unnecessary. No production
convergence/Franka/general-scene acceptance yet. Main migration ticket stays open.
Video cross-comparison.mp4: top AL tangent, bottom radial tangent; left nonlinear
endpoint, right linear force recovery. Inspected frame168, verified201frames/6.7s.
Report results/fb-native-lifecycle/cross.html; full metrics cross-audit.json.

### 2026-11-02: endpoint versus linear-update diagnosis
Evidence only, no production changes. Check geometry/base, decompose same-input normal difference into episode, activation, offset and actual movement; report witnesses. Scoped diagnosis complete; vibration mechanism/migration ticket remains open.

- [x] Confirm update order and same geometry. `finish_outer` publishes trial,
  performs native dual calls, then DAT. `finish_point` reads trial with stored
  normal/weights; it neither recomputes geometry nor reassembles a Jacobian.
- [x] Instrument original-penalty AL/endpoint and scaled AL/linear for200frames,
  1000nativePCG each, FP32, dt10ms5x10, no search. Instrumentation only reads
  state, computes shadow candidates and writes diagnostics, never solver data.
- [x] Identify same-input discrepancy, including late frames151–200. Production
  source and AOT unchanged. This is a diagnosis of prior experiments, not a new
  intervention showing which isolated ingredient causes the entire trajectory.

For unit episode, zero normal damping and unchanged offset branch, define
`a=lambda_old+kn*effective(depth_before)` and `delta_depth=-n.Jdx`.
Native endpoint normal force is `max(0,a+kn*delta_depth)` on that branch.
Experimental linear force is `max(0,max(0,a)+kn*(a>0)*delta_depth)`.
They coincide for a>0 but NOT for a<=0 followed by positive endpoint force.
The experiment's zero f/H row keeps force zero for THIS update; the next outer
reassembles and can activate it. This is a changed active-branch update, not merely
another algebraic implementation of identical Schur recovery. Native AL endpoint
evaluation is not itself evidence of an implementation bug or relinearization.

Original-penalty run: cloth support ids/weights match at every checked row.
Normal damping is exactly zero. Where the initial branch is active, episode=1,
and conditional-offset branch unchanged, linear/predicted-endpoint difference
max3.4943223e-6N. Thus same-branch equivalence is numerically verified.
Actual witness frame177/outer4/row1, clothvertex102 against boxvertices125/127/128:
old normal multiplier .003103314N, kn1600.1896N/m, episode1, offset0;
depth_before=-.18767017mm, depth_after=7.68651485mm (trial constraint depth,
NOT committed geometric penetration). Initial unprojected force=-.29720452N,
so f=Hnn=0. Native endpoint=12.302984N; experimental linear candidate=0N.
This witness isolates inactive activation: offset and episode have no effect;
actual versus predicted position changes the result by about2e-6N.

Other differences exist. Original-penalty late-frame witnesses:
- Conditional offset branch: frame164/outer1/row110, linear .00234653N,
  native endpoint .75247335N; offset .46882951mm and kn1600N/m.
- Episode weighting: frame165/outer1/row187, episode .65609992,
  linear .39367089N versus endpoint .60001719N.
- Actual position vs linear predicted position can also cross the conditional
  offset branch. Do not label this residual as only floating-point rounding.

Summed absolute staged differences over late cloth rows in original-penalty run:
inactive activation6635.596N, conditional offset929.914N, actual movement125.269N,
episode/row rounding2.939N. These are sums over row evaluations, NOT physical
net force, percentages of vibration causality, or independent effect estimates.
Quiet scaled-linear trajectory: stable-branch error2.40654e-6N, no support mismatch;
maximum late same-input endpoint/linear difference .00883453N. These trajectory
statistics are not a matched cross-trajectory causal comparison.

Correction to previous user-facing attribution: 'same linear equation' alone is
insufficient explanation. The experiment freezes the inactive normal branch for
force writeback, carries assembly episode weights, and retains the old conditional
offset branch in its linear extrapolation. Low vibration does not establish that
this is the correct physical solution, nor that native Schur elimination is wrong.
Evidence: results/fb-native-lifecycle/diagnose_force.py,
diagnose-original-decomposition.json, diagnose-linear-decomposition.json,
diagnose-normal-decomposition.json and original/linear compressed outer logs.
Disk filled during diagnosis; outputs initially used /dev/shm, then copied here.
Rebuildable temporary AOT/dependency directories were relocated from /tmp to
/dev/shm with symlinks retaining their original paths; no experiment evidence deleted.

### 2026-11-02: quantify AL linearization discrepancy
User asks to quantify nonlinear AL update relative to this outer linear system.
- [x] Read-only original trajectory: per-row force remainder and projected-linear remainder.
- [x] Map differences through fixed J transpose; compare to remaining PCG residual on soft vertices.
- [x] Separate normal activation, offset, weighting, movement and final projection; report late and full-run statistics.
No solver/production law change; frozen-bulk residual is not full nonlinear equilibrium.

Ran `quantify_remainder.py shadow --tag native-remainder --frames 200` and an
independent `native-remainder-repeat`, thread counts1. Native FP32 assembly,
RF+9PCG, nonlinear endpoint AL and DAT unmodified. No host matrix/force publishing
(unlike previous reconstructed ablation), no bulk solve, no alternate trajectory.
1000PCG per run, no failure. Offline residual accumulation FP64, permitted by user.
Signed identity: r=b-K*dx, raw force=f0-H*Jdx. Replacing the force while keeping
bulk and J frozen gives r+J.T*(endpoint-raw); projected-linear control uses
r+J.T*(projected-raw). This is neither the next outer residual nor full nonlinear
material/contact KKT residual. Restrict all reported nodal statistics to free
soft vertices, avoiding mixing rigid torque and force units.

Frames151–200,250outer samples; each sample RMS of nodal force-vector magnitudes:

| quantity | median N | P95 N | maximum N |
| --- | ---: | ---: | ---: |
| remaining PCG residual | .006774791 | .02436563 | .07164962 |
| projected linear force, frozen-bulk residual | .02554481 | .17852282 | .36598752 |
| native AL writeback, frozen-bulk residual | .55520181 | 2.35895607 | 4.87394497 |
| endpoint AL with original assembly episode weight | .48092381 | 2.21447485 | 4.80203698 |

Median staged normal-force difference mapped to nodes: activation .46659057N,
offset .09739006N, episode/row-rounding3.10638e-7N, actual-vs-linear movement
.00562337N. Tangential endpoint-minus-projected difference .23882693N.
These component norms do NOT add and are not causal vibration percentages.
13775/60309 late cloth row evaluations have initial unprojected normal force<=0
and endpoint normal force>1e-4N. Largest single cloth-row full force difference
against projected-linear candidate10.59991N. Original frame-end motion remains
the original trajectory: alternate forces are measured only, never committed.

Across both runs shared statistics agree within4.45e-16N; signed residual
decomposition max5.69e-14N; native force oracle max7.47e-6N; unchanged active
normal branch max3.43e-6N. All-frame medians: PCG .00573366N, AL .44689474N,
projected linear .02186147N. Thus the observed contact model discrepancy greatly
exceeds remaining Krylov error; projection is also nonzero. Nonlinear AL evaluation
reveals branch-crossing mismatch; it is not proof that AL creates an algebraic
error, or that freezing activation is physically correct. Root-cause remedy and
production migration remain open.

Evidence: results/fb-native-lifecycle/quantify_remainder.py,
native-remainder{,-repeat}-remainder.json.gz, remainder-summary.json,
remainder_report.py, remainder.html and remainder-residual.png (visually checked).

### 2026-11-02: authorized native force recovery
User: 做. Replace only post-PCG mesh/plane force writeback with frozen-row recovery and force projection. Preserve penalties, history lifetime, material/PCG, DAT and search. Validate same-input algebra, sandwich and Franka, and measure added cost.
- [x] GPU implementation, no host solves or extra PCG.
- [x] Frozen-row recovery oracle including 6D/ABD and planes; recovery consumes post-search assembly displacement, with ABD basis conversion.
- [x] Sandwich200frames and Franka1260frames compared to matched pre-change baselines.
- [ ] General scenario acceptance: Franka second-fold outcome is materially changed.
- [x] Recovery kernel timing and before/after video/frame review.

Native implementation evidence: results/native-force-recovery/index.html,
check_variants.py/variants.json, audit.py/oracle.json, timing.py/timing.json,
sandwich.mp4, franka.mp4 and franka-{before,after}/record.npz.
Mesh recovery reuses inputs channels17:20; plane recovery has its own force buffer.
Recovery runs after search and before trial transition clears displacement.
Bounded blocks stride over actual rows; no capacity-sized empty launch and no
host force copies. ABD direction is reconstructed from the scaled PCG coordinates
and the frozen basis, avoiding the pre-search body.direction cache.
Native penalty growth is still based on the original endpoint condition; force
and episode state publish the recovered force using the existing lifetime rule.

Sandwich200frames,dt.01,5outer,RF+9PCG,no search: late relative-height second
 difference RMS0.674451513→0.021636867mm (31.17× reduction); late relative-height
range3.98596885→0.419380613mm. Maximum edge/initial length1.7956744→1.1813304;
no downward-oriented triangles. This does not establish exact nonlinear equilibrium.
Read-only1000outer oracle:192683mesh rows; maximum force-component error
5.9371814e-7N.69638initially zero force/curvature rows remain zero within recovery;
36343same-slot/same-id zero outputs become positive at the next outer assembly.
All10soft/6D/ABD, mesh/analytic and one/two-world synthetic oracle variants pass;
see raw absolute errors in variants.json. Tests include area-weighted history.

Franka original controller/model,1260frames,dt1/120,5×10,search,RF,8DAT,ABD:
both complete without failure. First lift remains, but second-fold motion differs;
frame960max cloth height155.7→77.3mm, frame1260max122.7→43.8mm. This is NOT
accepted as a successful equivalent double fold, and quieter sandwich motion is
not evidence that this force update alone solves the full production problem.
Do not attribute the changed outcome to a specific mechanism without a further
controlled test. Native implementation follows the authorized change; scenario
acceptance remains open rather than declaring universal success.

Recovery-only synchronized graph timings at sandwich20/150/200 and
Franka300/900/1260: median6.48–9.26us/outer,32.4–46.3us for5outers. Seven
samples, each20replays of100recovery steps; excludes original finish kernels,
compilation, rendering and recording. Not an end-to-end before/after timing.

### 2026-11-02: user rejects lagging Franka baseline
User identifies that BOTH AL and recovered-force videos lag, and requests initial-guess/AOT audit before attributing a difference to force recovery.
- [x] Trace actual loaded native variants:135 variants; source fingerprint audit finds stale ABD material assembly variant.
- [x] Compare prior successful experiment initialization: prior target experiment sets soft displacement=target-position and dynamic ABD trial=inertia; current source initializes both from committed state.
- [ ] Isolate initial-guess change with old endpoint AL and recovered-force AL on the SAME saved input and current verified artifacts.
- [ ] Replace the misleading Franka comparison and record correct configuration.
Previous Franka inference is withdrawn; original baseline was not the prior target-initial experiment. Contact coefficient/formulation conclusions must not be drawn from this lagging baseline. The stale material kernel is an independent build discrepancy, not yet a proven source of the visual lag.

## 2026-11-02: remove ambiguous initial-guess experiments

User requests deletion of initial-guess options and obsolete result/test clutter after both Franka comparison arms visibly lagged.

- [x] Fix the verified target initial guess as the sole soft/ABD production path; preserve substep continuation and existing 6D initialization.
- [x] Rebuild matching AOT and check actual frame-entry state.
- [x] Replace the invalid Franka comparison with target-initial AL versus target-initial linear recovery, same 5x10 input.
- [x] Remove obsolete initial-guess drivers, alternate source/AOT selectors, and their bulky recordings; retain compact evidence and canonical inputs.

Same-input 1260-frame audit (all status 0, current rebuilt material kernel): anchor-initial original AL has maximum cloth height 144.784 mm at frame 800 and 148.878 mm at 1260. Target-initial original AL: 19.655 / 30.572 mm. Target-initial linear recovery: 20.092 / 26.129 mm. Both target runs lift normally at frames 300 and 960. Actual initialization probes confirm soft and dynamic ABD trial equal inertia target exactly in both target arms. The prior Franka video used anchor initialization in BOTH arms and is invalid as a comparison to the previously working target baseline.

Verification: 12 prediction variants rebuilt in 19.47 s; all 135 variants exercised by the Franka test verify against current source with 0 discrepancies. Frame-entry tests pass for soft/ABD target, unchanged 6D poses, prescribed soft/kinematic targets. Substep continuity tests pass for 6D and ABD trial, PCG and joint state. Production full double fold: 1260 frames, 5x10, native line search, 8 DAT passes, status 0; positions at every frame 1–1260 match the isolated verified target-recovery trajectory bit for bit. Frame 0 of the diagnostic eager capture was not initialized in its record; comparison/video excludes it.

Single repeat entry: `tests/robot/check_franka_double_fold.py`; fixed current checkout and build/native, fixed model/motion and budget, no initial/source/AOT CLI selectors. Removed 2.279 GiB of obsolete experiment directories, wrong recordings and source copies. Small JSON evidence retained under `results/native-force-recovery/retired-summaries`; exact removed paths in `cleanup.json`. Current report corrects the invalid original Franka comparison. Historical sandwich results are explicitly labelled as preceding the target-initial correction, not rerun or reaccepted here.

## 2026-11-02: user rejects curled cloth as reproduction of stable recovery

User observes that the earlier recovered-force cloth was flat and almost motionless, whereas the native-recovery video curls upward. Audit outputs and configurations; do not change production parameters to conceal the difference.

- [x] Identify original stable video: `fb-native-lifecycle/cross-comparison.mp4`, AL tangent/linear update arm uses local-scale normal stiffness; original native penalty is a separate arm, not the flat reference.
- [x] Measure the same frame/late window from saved trajectories. At frame170 cloth maximum-minus-minimum z: local-scale AL linear 0.0143945 mm; original-penalty host AL linear 6.5510748 mm; original-penalty native recovery 6.6589219 mm. Late50-frame relative-height temporal range: 0.0148426 / 0.3144101 / 0.4193806 mm. Thus the earlier host experiment already curls when original stiffness is restored. Native recovery alone did not reproduce the flat reference. Source: `video-discrepancy.json`.
- [x] Rerun current target-initial production sandwich, distinguish it from the historical anchor-initial video left on the page, and correct the comparison/report.

The preceding 31x reduction is a temporal second-difference statistic. It does not measure flattening or establish absence of visible deformation. The isolated original-penalty comparison supports benefit from linear force recovery but not sufficiency for the user's desired motion. No new physical-parameter change is authorized by this audit.

Current unmodified production rerun: 200 frames, dt .01, 5x10, RF, no line search, target-initial soft state, fixed checkout/native paths; native manifest a2d44f28aca6d5b2edec2a3a1f994a61c9a62d02bbc2ebe755b0e6309eb2eb82. Frame170 height spread1.341462mm, frame2001.352135mm; late relative temporal range2.481948mm, second-difference RMS0.121049875mm. Less curling than old anchor-initial native recovery, MORE late motion; desired flat/stable behavior remains unresolved. Four-way video uses saved inputs and identical camera/physical frame, with explicit configuration labels. No production algorithm or parameter changes in this audit.

## 2026-11-02: trace the origin of upward curling

User asks why the cloth curls upward. Read-only trace of the current production sandwich, preserving initial guess, stiffness, 5x10 budget, force recovery and DAT. Investigate earliest spatial height separation, per-outer displacement, assembled contact normal/tangent force, inertia/material RHS, and accepted versus trial motion. Frozen-system CPU direct calculations are diagnostic only, never substituted into the trajectory. Applicable contracts: dual-state-local-pcg, contact-storage, plane-contact; mathematical conventions: runtime, dual-state-dat.
- [x] Trace upward-motion onset and locate responsible vertices/contact rows.
- [x] Separate PCG displacement from DAT acceptance and inertial carryover.
- [x] Test the proposed causal explanation with same-system force/RHS evidence; state limits of inference.

Read-only instrumented 200-frame trajectory is BITWISE identical to the preceding uninstrumented current production run. Trace every outer's q, anchor, target, RHS, normal lower/upper, tangential force, inertia, direction and final trial/anchor; CPU direct solves on frozen systems for frames8–20. All direct calculations are diagnostic and never published.

Frame15/outer2, edge vertex109: PCG dz+1.565174mm, exact same-system dz+1.584035mm; DAT anchor equals trial at this vertex. Exact linear RHS decomposition: lower-box normal +1.612513mm, upper normal +0.000654mm, tangential −0.024990mm, soft inertia −0.003427mm, remaining bulk −0.000715mm; sum identity error1.32e-16m. Normal-only coupled row contributions may have either sign and are not independent physical experiments.

Three concrete rows: vertex109 VT has zero force/H, depth0.454259mm, offset0.474240mm, old normal multiplier0. Its neighboring EE(109,120) weights0.039764/0.960236, fn1.017898N, k1600.473, old lambda_n0.483174N, offset0.138851mm; zero-normal-force linear correction0.635998mm. Vertex120 VT requires0.427751mm. Nearly coincident supports therefore request different normal corrections; raising the lightly weighted endpoint109 helps reduce the EE residual while the neighboring vertex is strongly anchored by its VT row. EE(108,109) has a similarly small endpoint109 weight0.025642 and normal force0.516090N. No inverted normal in these witnesses. Removing BOTH EE rows' frozen Hessian and RHS only in the CPU diagnostic reduces exact dz1.584035→0.422157mm (residual3.78e-16); no contact removed in production.

The effect is not solely a PCG direction error: frame16/outer1 max-up vertex118 PCG1.321415mm versus exact1.322316mm, lower normal contribution1.405598mm. Frame17/outer2 vertex97 PCG0.656012mm versus exact0.675070mm, lower normal contribution0.742832mm. But frame11/outer5 vertex55 has PCG+0.376725mm versus exact−1.019672mm: finite-budget solve errors also occur and cannot be universally excluded.

Inertial carryover: vertex109 committed z goes10.000840→11.223334mm at frame15; frame16 target is11.464828mm, consistent with the ordinary velocity/gravity formula. This propagates the accepted rise, not a new upward force or an initial-guess option.

Important counterevidence: substituting the historical local normal scale ONLY in the saved frame15/outer2 state gives exact dz1.941337mm, worse than1.584035mm; other frozen witnesses change in both directions. This diagnostic recomputes the corresponding normal force/curvature and Coulomb response, with original-field force reconstruction error at most7.17e-6N. Therefore the old stable trajectory is not proof that reducing instantaneous k alone fixes an already developed state; history/active-set evolution and stiffness interact. The origin of each row's divergent history is not yet audited as a transfer bug. No production edits or parameter tuning performed. Evidence: curl-trace.npz/json, curl-system-*.npz, curl-summary.json.

## 2026-11-02: use actual FBA to debug upward curling

User asks to use FBA to debug. Diagnostic only; production unchanged.
- [x] Run actual SolverFBA through full sandwich impact/settling with current scene inputs and non-PD force evaluation, trace contact supports and vertex motion.
- [x] Feed captured Vertex bulk/contact geometry into actual FBA contact core; record limits: cold-state comparison does not isolate the continuous-trajectory cause.
- [x] Record verified observations, invalid adapter cause and remaining limits; do not call radial-extension surrogate actual FBA.
Reference: existing experimental coupled-contact contract and its diagnostic-only authorization. CPU reference FP64 authorized; actual FBA internal NSN is existing FP64.

### FBA diagnostic results and user correction

Completed actual FBA core evaluation on65captured production systems (frames8–20, every outer), plus full200-frame actual FBA trajectories with1000phase traces. Current Vertex trajectory is bitwise identical under instrumentation. No production source or AOT changed. FBA matrix oracle maximum error0, RHS error2.85e-14, bulk balance error1.41e-9N. Frozen core uses identical Vertex bulk and contact geometry, but cold lambda/omega and physical gaps; it is NOT a matched warm-state or identical finite-penalty objective. User correctly points out that this cannot explain why FBA's OWN continuous trajectory is stable. Do not present the cold-state probe as refuting that stability.

Original FBA PD full trajectory is stable and phase trace matches its uninstrumented trajectory bit for bit. Frame17 spread before five outers0.447210mm→0.101618mm; telescoping material/free reductions0.213303mm, contact/recovery reductions0.132289mm. These are stage observations, not isolated causal contributions. Vertex frame17 ends at2.599715mm spread.

Found invalid previous non-PD adapter: results/sandwich-fba-nonpd/nonpd.py calls original _run_pd_local_phase_eager (which includes the free solve), THEN evaluates replacement forces and changes RHS. FB evaluates the stale PD free position, whereas primal recovery uses modified RHS. Edge ordering/rest data verified identical in this scene. A separate diagnostic adapter fba_nonpd_stage.py now replaces force/RHS at the SAME pre-solve iterate, BEFORE the free solve; actual FBA source unchanged.

Controlled full200frame5x10 result with physical-bending bulk setup: invalid old adapter final spread10.476206mm with support loss; consistent-stage adapter final spread0.105543mm, minimum final cloth z10.453351mm, lower-box center5.000055mm (halfheight5mm), late relative-height temporal range0.140853mm. Consistent non-PD forces with original PD bulk weights also settle, final spread0.121532mm; baseline original PD final spread0.057457mm. Thus earlier failure is NOT evidence against FBA's full-trajectory stability and must not be cited to rule out non-PD material compatibility. Constant bulk/operator versus coupled-contact evolution/recovery are still not causally isolated.

Actual Coulomb box clamp preserves normal lambda and only clips tangents; both AL and FBA intermediate solves can contain negative normal values. Do not claim FBA's normal clipping explains stability. In the native frame15outer2 witness the linear normal force at neighbor VT is−0.129916N before production projection. An exact offline normal-inequality solve retaining native tangential block and AL shifted boundary changes its edge rise1.584035→0.942554mm; not sufficient and not a universal fix.

Task evidence collected; underlying production curling ticket REMAINS OPEN. Full report results/native-force-recovery/fba-debug.html, stage arrays fba-curl-pd-stages.npz, corrected non-PD array fba-curl-nonpd-correct-stage-physical-bending.npz. User's full-trajectory criterion takes precedence over the supplemental frozen probes.

## 2026-11-03：继续沿实际 FBA 完整轨迹定位

用户要求继续查 FBA 自己跑完整程没有翘起。
- [ ] 在修正后的非 PD 材料阶段中重复已存在的 AL 接触替换，避免使用已被证伪的旧嫁接时序。
- [ ] 比较完整轨迹形变、支撑和波动，区分完整流程差异与单步骤因果。
生产源代码与 AOT 保持不变。

### Completed full-trajectory contact-feature interventions

No production src or AOT change. Isolated drivers native_row_ablation.py and row_ablation_report.py/video.py, current sources and native library, target initial, dt10ms,5outer/RF+PCG10,no search. These are diagnostic interventions, not authorized production deletion of contact rows.

Old ALReference rerun in corrected non-PD actual FBA failed: lower box first sinks, upper box crosses cloth at frame12, nonfinite by frame18. This adapter also replaces rigid-ground FB with finite1600N/m AL; therefore it is NOT a soft-contact-only comparison and provides no isolated FB-vs-AL conclusion. Saved fba-al-full.log and full failed trace; excluded from stable evidence.

The concrete native rows lifting vertex109 at frame15outer2 all use the internal lower-box top diagonal (125,127), not an exposed physical box edge. Coplanar top triangles are(125,126,127) and(125,127,128); diagonal is70x70mm across the flat face. In full soft-only repeat ALL selected lower edges remain(125,127). Vertex point-face and edge-edge rows have independent multipliers/offsets and different effective zero-force boundaries. Actual FBA box queries have no such mesh diagonal; vertex109 has its particle/box row instead. This does NOT imply all FBA-derived references lack EE: the earlier native-geometry coupled reference retained them and could also be stable.

| Diagnostic | Final height spread mm | Last50 relative z range mm | Last50 second difference RMS mm | Frame-end triangle-box intersections |
|---|---:|---:|---:|---:|
| sandwich-current | 1.352135 | 2.481948 | 0.121050 | 0 |
| row-ablation-shadow | 1.352135 | 2.481948 | 0.121050 | 0 |
| row-ablation-repack | 1.977277 | 2.536413 | 0.106309 | 0 |
| row-ablation-flip-diagonal | 3.293565 | 3.450221 | 0.054769 | 0 |
| row-ablation-soft-no-lower-ee | 0.046236 | 0.204661 | 0.002340 | 0 |
| row-ablation-soft-repeat | 0.248148 | 0.278142 | 0.010568 | 0 |
| row-ablation-soft-dat-audit | 0.080753 | 0.208302 | 0.010439 | 0 |
| row-ablation-soft-flip | 0.158216 | 0.227953 | 0.007709 | 0 |
| row-ablation-soft-tangent | 0.367000 | 0.267959 | 0.010645 | 0 |
| row-ablation-soft-normal | 0.264270 | 0.428377 | 0.014066 | 0 |
| fba-curl-pd-stages | 0.057457 | 0.076123 | 0.020051 | 523 |
| fba-curl-nonpd-correct-stage-physical-bending | 0.105543 | 0.140853 | 0.060367 | 279 |

Neutral read-only run reproduces native trajectory bitwise. Neutral matrix repack preserves curling despite changed finite-precision arithmetic; BSR readback maxrelative error in elimination runs <1e-8. Repeated elimination trajectories are NOT bitwise identical; retain all three outcomes. Upper footprint at least25vertices for full EE removal; all Vertex elimination runs have no frame-end SAT intersections, lower gap remains positive~0.0008mm. Frame-end SAT is not continuous collision certification. Initial broader no-lower-ee arms also removed rigid-rigid EE; do not use those as the isolated cloth-only evidence.

Reversing only lower-box top triangle diagonal leaves physical geometry, mass, inertia and positions unchanged; native final spread becomes3.294mm. The flipped-diagonal + cloth/lower EE-off run reduces it to0.158mm. Cloth-only force/Gram interventions keep upper contacts, rigid-rigid contacts, VT, geometry search and DAT intact. Tangent-only removal also reduces late vibration, so normal stiffness alone is not the isolated explanation. Normal-only removal necessarily changes later Coulomb bounds.

DAT audit uses all1000outer acceptances, excluding the200frame-initial accepts (1200recorded calls reshaped200x6, first excluded). Last250outers: native proposed-up RMS0.113500mm vs EE-off0.006090mm; accepted-up0.080519 vs0.005591mm. Proposed-down RMS0.061786 vs0.043674mm. Hence upward excitation is reduced BEFORE DAT, not just masked by acceptance. However zero accepted displacement fraction grows35.4%→94.2%, and DAT still truncates remaining downward motion; quietness is NOT evidence of complete force equilibrium or a production-quality EE deletion.

Finding: under current native low-budget AL workflow, the extra cloth/internal-diagonal EE responses are a major source of persistent upward excitation. This is a full-trajectory causal intervention with a neutral control, independent repeats, inverse top-diagonal control and support audit. It refutes attributing all improvement exclusively to bulk inverse or FB, without establishing a universal cause of all FBA stability. Remaining issue: preserve complete collision coverage while making coplanar surface contact/history/friction treatment consistent; do NOT silently deploy deleted EE rows. Ticket remains OPEN.

- [x] Repeated the existing ALReference under corrected material stage; identified why it is not an admissible soft-only comparison.
- [x] Completed full-trajectory controlled native feature interventions and independent repeats.
- [x] Audited frame-end support/intersection and actual motion before/after DAT; preserved limits.
- [x] Published actual-scale200frame video, height maps, raw audit and updated fba-debug.html.

## 2026-11-03: area partition / mesh tessellation controlled comparison

User approved the proposed literature-guided experiment (`do`). No production adoption.
- [x] Verify existing GPU area allocation against an independent same-input partition and response scaling oracle.
- [x] Run complete 200-frame native 5x10 trajectories for original, reversed and refined lower-box top triangulation, with and without existing area partition.
- [x] Control overall stiffness: fix a reference area from baseline same-input contact tangent trace, then reuse it without per-frame or per-mesh retuning. Report canonical 25e-6 m² separately.
- [x] Compare upward spread, late vibration, contact response, DAT acceptance and support/intersection; publish video and retain raw evidence.
Read contact-area contract/math, sandwich experiment contract, vocabulary and preceding task evidence. Literature motivates testing spatial overcounting, not assuming an IPC result proves an AL defect. Underlying curling ticket remains open.


Completed ten full200frame runs (three meshes × unweighted/canonical/matched plus independent matched-original repeat). Source/AOT and production defaults unchanged. Native baseline and independent matched-repeat are both bitwise identical to their respective references. CPU area oracle maxrelative3.35e-7, response force/H scale error5.73e-8, area budget error3.47e-18m². Numeric publication is unique, not duplicated: area-enabled geometry stores response and only area stage publishes numeric rows. Initial instrumentation incorrectly inspected pre-publication Inputs, failed at frame4, and was corrected to derive expected Inputs from Response and normals; failed probe excluded, no production bug inferred.

Reference area from baseline1000outer sum soft-contact tangent trace:1.5137368252399026e-5m². Fixed for every mesh; same-input aggregate stiffness equals original by construction, not equal full matrices or force. Canonical25e-6m² yields60.5495% of original same-input aggregate. No outcome-based tuning.

| Mesh | Unweighted final spread / late range mm | Canonical area final spread / late range mm | Matched area final spread / late range mm |
|---|---:|---:|---:|
| Original diagonal |1.352135 /2.481948|0.039205 /0|4.747916 /4.172654|
| Reversed diagonal |3.293565 /3.450221|3.140951 /3.104398|0.149051 /0.132642|
| Four top triangles |2.583562 /2.570792|0.209764 /0.436577|2.625960 /1.215238|

Matched original independent repeat identical at every frame. All ten: zero frame-end triangle/box intersections, zero vertex penetration, minimum top gap about0.0008mm, upper footprint≥25vertices. Canonical original is stationary late but97.9% outer/vertex samples accept zero motion and trial-anchor RMS0.02575mm; do not call converged. Matched original accepted-up RMS0.071115mm remains, so weighting does not remove upward excitation generally. Remaining mesh dependence is substantial under both normalizations. This rejects adopting current area allocation alone as a solution, not all possible consistent contact discretizations. Distinct row histories/offsets remain a hypothesis, not proven cause here. Underlying curling ticket remains OPEN.

Published results/native-force-recovery/area-comparison.html, six-panel same-scale full trajectory video, area-summary.json and area-provenance.json. No change to production default or contact law.

## 2026-11-03: direct-solve exclusion of inner linear accuracy

User: first rule out solve accuracy, use direct solve. Continue the same area/tessellation experiment.
- [x] Replace only the installed assembled linear solve by offline FP64 LU on the same free-DOF matrix/RHS; publish FP32 displacement and matching residual through existing downstream fields.
- [x] Audit linear residuals before/after FP32 publication and compare native PCG10 on identical captured inputs; do not equate five outers with nonlinear convergence.
- [x] Run all three tessellations × unweighted/canonical/matched area for200frames, fixed previous reference area; compare geometry, vibration and DAT acceptance; publish video/report.
No source/AOT/default or contact-history-law change. Existing offline FP64 authorization applies. Exact inner solve has no meaningful unfinished Krylov direction; any native PCG executed here is shadow diagnostic only.


Completed9full200-frame trajectories /9000FP64 LU solves on the actual current FP32 BSR/free-DOF operator, no symmetrization or regularization. Published FP32 displacement/residual/soft output;6D body consumes the same displacement. Native PCG10 only shadow, its output discarded; exact solve clears unfinished Krylov history. Shadow PCG residuals are on direct-run states with no unfinished direction, not original PCG trajectories. No production changes.

Max relative linear residual1.368e-14 before FP32 publication,2.119e-6 after. Native PCG residual identity discrepancy≤7.791e-6 relative verifies dense extraction against native operator arithmetic; matrix asymmetry≤1.615e-11 relative. No input modifications to histories or contact geometry.

| Mesh | Unweighted PCG→direct final spread mm | Canonical area PCG→direct final spread mm | Matched area PCG→direct final spread mm |
|---|---:|---:|---:|
| Original |1.352135→0.022347|0.039205→0.019984|4.747916→0.059927|
| Reversed |3.293565→0.238444|3.140951→0.106373|0.149051→0.132455|
| Four triangles |2.583562→3.421798|0.209764→0.199149|2.625960→0.147990|

Unweighted direct late relative range0 /0.349572 /3.219710mm. Matched direct late relative range0 /0.188019 /0.029026mm. All nine direct runs maintain ≥25upper-footprint vertices, zero frame-end SAT intersections and vertex penetration, positive lower-top gap~0.0008mm. Original direct late zero-accept fraction85.1%; quietness is not proof of nonlinear equilibrium.

Conclusion: inner linear accuracy cannot be excluded and changes the original result substantially. Prior PCG10 tessellation tests cannot isolate spatial weights from finite-linear-iteration effects. Unweighted four-triangle case still curls/vibrates with accurate inner solves, so PCG truncation is not sufficient to explain every case. Matched area plus direct solve improves all three, but does not establish nonlinear convergence or mesh independence. Do not claim all problems solved; underlying issue remains open. Report area-direct.html,9-run area-direct-summary.json,linear audit and six-panel200frame video saved and visually checked.

## 2026-11-03: actual-PCG-trajectory preconditioned spectrum audit

User asks to investigate whether diagonal EE creates difficult spectral modes missed by PCG10.
- [x] Replay original PCG trajectory without writes; capture actual A/b/block inverse/RF input and output across impact and settling, verify bitwise trajectory.
- [x] Decompose actual PCG error against direct solve in the actual block-preconditioned eigenbasis; locate spatial error and lower-box diagonal EE contributions.
- [x] Evaluate frozen same-input EE-Hessian removal spectra and RF-PCG iteration convergence; distinguish conditioning, finite precision and changes to the physical problem.
- [x] Publish evidence and state exactly what supports/refutes the hypothesis. No new preconditioner, production code or dynamics intervention.

Read-only replay matches all 200 baseline frames bitwise. Captured 125 systems; aggregate impact/late statistics use 90 systems from frame 8 onward. Actual budget10 is one RF projection plus nine CG iterations. With the actual stored block inverse, median79.95% of error quadratic norm lies in the lowest10% eigenmodes. FP64 reproduction of the same budget differs from native by median6.14e-6 of the native-to-direct increment error (max0.00356): truncation dominates ordinary rounding. Frozen budgets20/50 reduce median error energy to2.42e-4/1.12e-8 of budget10. These are offline probes, not production changes.

Removing only lower-box diagonal EE Hessians and rebuilding the same block inverse type gives median paired condition ratio1.00106; original/noEE condition medians38.63/39.66. Budget10 error-energy ratio median1.138, not a systematic improvement. Frame11/outer5 condition677.82→677.88; frame12/outer4 condition39.32→39.70 and native/direct maximum soft-component increment difference1.807mm before DAT. Diagonal strip contains25.6% of vertices and median24.9% of squared spatial error.

Conclusion: unresolved low spectral modes are real; these data do not support diagonal EE being the main creator of the difficult spectrum. EE effects through RHS, histories and subsequent branch/state evolution remain possible. Error quadratic norm is not physical energy, and pre-DAT increment error is not oscillation amplitude. No unique nonlinear vibration cause established; underlying ticket remains OPEN. Published spectral-audit.html, spectral-audit.png, spectral-findings.json, spectral-summary.json and captured systems. No production code/AOT/default changes.

## 2026-11-03: surface force distribution and tessellation sensitivity

User redirects effort from PCG error to force allocation and solving tessellation sensitivity.
- [x] Audit same-pressure nodal force and moment reproduction by existing row-area partition.
- [x] Implement isolated material-vertex quadrature on a connected planar lower-box face, independent of internal triangulation; keep actual boundary features and DAT.
- [x] Test original/reversed/four-triangle faces with the same fixed reference area, full trajectories and direct linear solves; verify force publication, pressure history transport, support and residual limitations.
- [x] Publish measured successes/failures without claiming full nonlinear or general curved-contact invariance.
References: contracts/contact-area.md, math/contact-area.md, contracts/sandwich-fba-contact-ablation-experiment.md, native contact response/recovery. Production defaults remain unchanged pending evidence.

Completed: native same-geometry uniform-pressure audit on aligned and sheared cloth, three rigid-face tessellations; native anchor unchanged. Aligned grids hide the defect (~1e-6 relative). Sheared grid under1Pa: current maximum nodal force bias20.2798% /18.6549% /20.2798%; total force≈0.0025N and net moments remain equal to roundoff. Changing only the diagonal changes local forces by up to20.28% of pressure×nodal area. Material-vertex quadrature reduces maximum bias to1.0914e-7 relative for all three, using actual published area weights. This is a discrete force allocation test, not a dynamic loading simulation. Same-input normal stiffness trace rises4.41% /4.32% /9.13%; improvement is not explained by lowering this scalar stiffness.

Mechanism: existing allocation A_e=B(A_i/(B^T1)) conserves total area, but assembly applies B^T again. Constant pressure therefore yields B^TB(A_i/(B^T1)), not generally A_i. Different internal edges change this force distribution without changing the physical face. The isolated correction chooses one closest native point/surface sample per material vertex on a connected coplanar face and applies A_i/A_ref once. Redundant interior-edge/reverse-VT samples carry no additional force quadrature; genuine boundary-feature treatment and all DAT constraints remain. Missing material-point coverage triggers a failed experiment rather than silent row deletion.

All full runs200frames,10ms,5outer, reference area25e-6m², unchanged no-linesearch baseline, same material/upper contacts. No production/AOT modification. Final cloth height spreads(mm), original/flip/four-triangle:
- Existing area + PCG10:0.039205 /3.140951 /0.209764.
- Vertex quadrature only, native feature history + PCG10:0.031631 /0.087232 /0.061964.
- Vertex quadrature + face/vertex pressure history + PCG10:0.017834 /0.052621 /0.027617.
- Vertex quadrature + face/vertex pressure history + direct:0.041005 /0.018877 /0.019711.
- Prior existing area + direct:0.019984 /0.106373 /0.199149.

Thus the smaller quadrature-only change already gives the major reduction; native history changes are not required for that observation. Do not claim the extra history change is necessary or statistically proven superior. An independent full-history flip repeat gives0.044568mm rather than0.052621mm; maximum vertex-coordinate trajectory difference0.053811mm, first differing frame4. Repeat is not bitwise identical, but remains far below the old3.14mm result.

Native response probe agrees exactly for all selected rows in completed runs. Full runs audited for triangle/box intersection, actual vertex penetration and retained upper footprint; see quadrature-summary.json. Small residual tessellation differences remain. The previous zero-position-change fraction is not a locking diagnostic; it is superseded by the actual factor/displacement audit below. This validates a planar-face quadrature correction experiment, not universal remeshing invariance, nonlinear convergence or a performance-ready production implementation. Underlying general issue remains OPEN.

Implementation/debugging provenance: first diagnostic selected no patches due quaternion ordering and was rejected as inactive; corrected wxyz-to-xyzw conversion. A CPU FP64 response oracle disagreed near the exact zero-force boundary and was replaced with the existing native FP32 response evaluator, not a relaxed pass criterion. Importing TileLang after loading the native runtime caused duplicate TVM registration; import before runtime creation fixed it. An overly narrow normal-alignment filter rejected coverage; patch association now uses the existing same-hemisphere-style threshold0.5 and connected coplanar topology, then selects closest point rows. A first-row selection prototype was superseded by closest-row selection; its earlier tags are not used as final results. No failed probe is counted as a passing trajectory.

Artifacts: surface-quadrature.html, force-partition-comparison.png, quadrature-trajectories.png, force-partition-*.json/npz, quadrature-summary.json, quadrature-stiffness-audit.json. Experimental scripts only.

## 2026-11-03: generic mesh quadrature and scale-aware DAT audit

User requests (1) implement mesh-general force integration ownership, (2) measure DAT alpha together with motion scale.
- [x] Replace lower-box-specific quadrature identification with topology/geometry-based handling of all shell–rigid mesh pairs; shared nodal budgets across faces, preserve genuine boundary contacts.
- [x] Verify geometry-preserving tessellation, rotated/nonplanar/sharp-feature meshes, local area budgets, force/moment publication and full sandwich trajectories.
- [x] Capture actual DAT alpha before acceptance resets it, candidate motion and accepted motion; verify their relationship and report truncation in physical units.
- [x] Update the report with measured outcomes and explicit scope.

Correction to preceding report: a zero accepted-position change alone is not evidence of locking. Both alpha and candidate motion scale, plus FP32 rounding, must be measured. No locking defect is established by the previous zero-acceptance fraction.


Implemented isolated MeshSurface / MeshAreaPartition / MeshQuadrature on all shell–rigid body meshes. No lower-body index, box orientation or assumed top-face triangulation in the allocation. Common coplanar topology collapses redundant interior samples; real noncoplanar and boundary features keep positive area. One nodal budget per opposing body / shell side; retained non-point rows are bounded by every participating vertex budget, remaining area goes to closest material-point samples. Native history is bytewise unchanged by allocation and the FP32 response evaluator is reused for force/H publication and recovery weights. Pure rigid and soft–soft rules unchanged; not a production GPU implementation.

A native crease subdivision test caught two actual issues and both were fixed: FP64-level coplanarity comparisons incorrectly treated FP32-rounded facet centers as new creases; comparisons now use a coordinate roundoff bound based on input precision. At a concave crease, equal-distance face samples selected by row order flipped the force direction (8.07% local difference); tied physical faces now share point area after per-face deduplication. The final native same-input subdivision differences are flat3.90847e-5, tilted3.35419e-5, crease2.72567e-5 relative (all<0.004%). Native nodal area errors remain FP32 rounding, with no over-budget allocation. True crease rows retained. Pure algebraic rotated/folded, permutation and duplicate-row tests pass (force allocation difference<=5.56e-17). These are geometric subdivision tests, not continuum convergence under physical shape changes.

Full nativePCG10/RF,5outer,10ms,200frames,no-linesearch baseline,25e-6m²,no history/material/initial-guess changes: final height spreads original0.0195801mm /flip0.0339942mm /refined0.0551371mm. Previous area allocation:0.039205 /3.140951 /0.209764mm. Both boxes now use the generic path (previous experiment only lower box). Late50frame relative height range0 /0 /0.00898583mm. All three have zero frame-end triangle-box intersections and vertex penetrations; upper footprint>=25 vertices; minimum lower gap~0.00079966mm. Publication response probes exactly agree. No claim of iteration convergence or performance from this offline adapter.

Coverage accounting: real edge-only contact regions can lack point samples and cannot in general realize all independent lumped vertex areas using scalar row weights. The allocation preserves those rows, bounds spent area, and explicitly reports unused budget (max7.8–8.0% of full nodal budgets in these trajectories). This is not a measured physical area error; exact clipping/integration of partially covered material triangles has not been implemented. Synthetic unequal-budget edge-only test reports the unrepresented measure rather than claiming exact nodal reproduction. The broader continuum/partial-contact issue remains OPEN; tested shell–rigid generalization and requested DAT measurement are complete.

DAT: recorded 4,800 acceptance calls across new three meshes and native flip baseline, including800 frame-initializations; compared every stored alpha/displacement/reference with actual accepted anchor. FP32 fused-update result and candidate buffer agree exactly in every call. Read-only native flip trajectory is bitwise identical to prior area-flip-canonical. Late original: median candidate36.3432µm; vertical36.3425µm, horizontal0.0950µm; all candidates have downward z. Medianalpha1.15878e-7; median alpha*motion5.47403pm. Alpha exactlyzero21.4876%; nonzero alpha/motion rounded to unchanged position75.0645%. The high unchanged-position count therefore mixes exact truncation with representational rounding; it is neither evidence that candidate motion is tiny nor a standalone locking defect. Inward normal rejection while resting on the lower box does not demonstrate blocked necessary feasible motion. Refined late relative range8.99µm vs native flip3.1044mm.

Artifacts: mesh-quadrature.html, mesh-quadrature-summary.json, mesh-quadrature-trajectories.png, dat-scale-audit.png, mesh-quadrature-audit.json, mesh-native-{flat,tilted,crease}.json/npz and area-mesh-{original,flip,refined}.json/npz. Scripts isolated in results/native-force-recovery; no source/AOT defaults changed this turn.

Final numerical audit: a provisional absolute2e-11N resultant assertion was overly tight for stored FP32 barycentric weights (tilted maximum3.72e-11N, crease2.38e-11N). Replaced that arbitrary test with the actual stored-weight closure plus FP32 force-arithmetic rounding bound; all cases satisfy it. Raw measured resultants and derived bounds saved in mesh-native-conservation-check.json. Native nodal-area and subdivision checks pass unchanged. No algorithm or simulation tolerance was altered for this check.

User requested videos. Rendered the actual saved200-frame native and mesh-quadrature trajectories, no simulation rerun. mesh-quadrature-flip.mp4 gives the reversed-diagonal side-by-side; mesh-quadrature-all.mp4 shows all three tessellations (top old, bottom new). Fixed identical camera/physical scale, cloth only to prevent box occlusion, no deformation exaggeration or position interpolation,30fps from10ms frames (0.3× real speed),201 frames/6.7s. Verified final image and encoded frame count; provenance includes input hashes. Page: mesh-quadrature-video.html.

## 2026-11-03: broad dynamic mesh-quadrature validation

User explicitly requests the distribution be tested in varied actual scenarios rather than only flat static tests.
- [x] Run paired old/new full trajectories on tilted support, creased support, faceted curved support, real boundary/overhang, moving contact patch, stronger impact, grounded cloth and refined cloth.
- [x] For each scenario, also subdivide the rigid surface without changing its physical shape; identical settings across allocation variants.
- [x] Audit contact coverage, force publication, geometry, vibration, motion and tessellation sensitivity; report failures rather than retune parameters.
- [x] Publish scenario table and synchronized videos for representative or failing cases.
No production adoption, extra solver iterations or material damping is authorized by this validation request. Preserve the current prototype; if the broader tests expose a defect, record and isolate it before changing the experiment.

Interim broad-test evidence (fixed prototype throughout): native coarse/split curved support late relative ranges0.5373/0.8273mm, new allocation0.8262/2.0210mm. Inclined new coarse/split0.0272/0.5757mm despite identical intended surface. New curved cases also reach52.9–61.3% unused nodal budget versus~8% in flat sandwich. This is not established as the sole cause of motion, but invalidates a claim that the current scalar row allocation completely represents a general curved contact domain. Preserve these failures; do not tune the method during the matrix. All completed sampled-frame closed-mesh geometry audits so far have zero inside vertices and crossings.


Completed all32 trajectories, each200 frames at10ms,5outer/nativePCG10/RF,target initial, unchanged no-linesearch baseline and feature history. Same25e-6m² reference area across both methods and rigid tessellations; no response-dependent tuning. Runtime fixture changes are documented per scenario. Closed rigid meshes are independently audited on201 saved states per run (6,432 states total): zero inside cloth vertices and zero edge/face crossings in either direction. These checks do not certify between-frame collision or soft/soft self-intersection. All16 new allocation response probes match native published force/H exactly; no area budget overspend beyond rounding. All32 DAT audits match the FP32 fused position update exactly. Every case retains some cloth vertices within the impactor's projected footprint; that alone is not a force-balance certificate.

Metric: largest material-vertex peak-to-peak relative vertical position over final50frames, subtracting cloth mean height each frame, millimeters. This measures motion; edge draping and curved support may have legitimate deformation. It is not a new pass/fail gate.

| Scenario | Old/base | New/base | Old/subdivided | New/subdivided |
|---|---:|---:|---:|---:|
| tilted | 0.775020 | 0.027198 | 0.876714 | 0.575734 |
| crease | 0.134661 | 0.128114 | 2.265158 | 0.096096 |
| curved | 0.537290 | 0.826169 | 0.827290 | 2.021026 |
| edge | 2.242827 | 0.600501 | 1.446288 | 1.453902 |
| sliding | 1.499683 | 0.000000 | 1.688047 | 0.471450 |
| impact | 1.365536 | 0.000000 | 2.796370 | 1.155516 |
| ground | 0.072267 | 0.093516 | 0.052461 | 0.111916 |
| fine-cloth | 0.000000 | 0.000000 | 0.323392 | 0.632653 |

Conclusion: allocation improves several scenes but is not a general solution to tessellation-sensitive dynamics. Curved support regresses under both tessellations; refined cloth regresses on subdivided rigid faces; ground relative range increases modestly (its second-difference metric does not uniformly increase). New tilted/impact results also remain substantially sensitive to rigid-face subdivision. The curved scalar allocation has52.9–61.3% unrepresented nodal budget; this reveals incomplete coverage, not proven causality for vibration or a physical area-error measurement. No production replacement or broad success declaration. No repeatability significance claim from this single-run-per-cell matrix.

Ground baseline test repair: an independent CPU area oracle initially rejected nearly tangent soft/soft rows before full simulation. The experiment changes only shell/rigid allocation. Restricted this oracle comparison to shell/rigid rows; actual first incident triangle/component labels come from native packed CSR. Both ground baselines then completed with unchanged simulation equations/settings. Newly added bytewise assertions cover unselected row buffers in subsequent executions; they are not retroactively claimed to have executed in the already completed16 new runs. Existing history equality and selected response checks ran throughout. Failed diagnostic captures/logs are retained separately, not counted as successful trajectories.

Artifacts: mesh-scenario-suite.html, mesh-scenario-comparison.json, mesh-scenario-all-audits.json, mesh-scenario-status.json, mesh-scenario-motion.png, eight mesh-suite-*.mp4 videos plus render hashes. Videos: four panels, leftold/rightnew, toporiginal/bottomsubdivided, fixed camera/scale, clothonly, no amplification, all201 saved states,30fps (0.3x speed). Production source/AOT unchanged. General physical partial-contact quadrature remains OPEN; requested broad validation is complete.

## 2026-11-03: diagnose broad quadrature regressions

User requests investigation of the broad test failures.
- [x] Capture identical-input allocation/force diagnostics on curved support and refined-cloth regressions; separate allocation changes from trajectory divergence.
- [x] Check unrepresented budget by loaded rows/body/side, and changes in allocated force at fixed contact response/history.
- [x] Publish measured causes, counterexamples and unresolved causal links without retuning or changing production.
Read contracts/contact-area.md, math/contact-area.md and the independent sandwich-fba-contact-ablation-experiment contract. This is diagnosis only; preserve the broad validation prototype and full-run evidence.


Diagnosis completed; underlying general quadrature issue remains OPEN. Two instrumented200frame replays, unchanged algorithm/settings, capture40 outer states each and before/after area-weighted responses. The new byte-equality guard initially rejected packed ID bit patterns that represent NaN as float; changed only the diagnostic comparison to uint32 bits, with no numeric value mutation. Frozen-geometry setup probes fixed whole-rest-buffer shape and area/reference-area diagnostic units; these failed probes are not successful tests.

| id | severity | finding | evidence | suggested action | done-status | user-action |
|---|---|---|---|---|---|---|
| MQ-01 | high | Closest native point row owns the complete patch/vertex budget; equal-distance ties use transient row index, although feature history/episode differ. | mesh_quadrature.py MeshAreaPartition.allocate candidate=(distance,r). Fine-cloth frame10 outer1 vertex170: equal squared distance2.07200878676872e-9m², episode1 vs0.5904899; permuting rows changes normal force0.531002678→0.313544354N, maxvertex0.217458324N and summed nodal changes0.803391683N. Equal-episode algebraic diagnostic reduces that vertex difference to1.24960e-5N. mesh-order-counterexample.json. | Assign quadrature traction/history to a physical sample identity; a row-index tie breaker alone cannot provide continuity or remeshing invariance. | corrected in isolated geometric experiment; see repair results below | y |
| MQ-02 | high | Same ownership changes occur in actual adjacent outers, transferring area across unequal histories. | allocation-switch-debug-fine-cloth-split.json:135 switches in32 sampled transitions,4 with frozen-state force change>1mN. Frame12 outer1→2 vertex161,1.208nm distance advantage,episode0.81→0.6561,normal response at the same outer2 state−1.918713→−1.554157N. Frame200 outer3→4 vertex352,7.28pm computed distance advantage,1.062mN→1.46nN. | Address MQ-01 as a sample-identity/traction problem, not contact tolerance or PCG tuning. | corrected in isolated geometric experiment; see repair results below | y |
| MQ-03 | medium | General partial-coverage allocation remains dependent on candidate membership and facet subdivision even with constant pressure. | mesh-frozen-curved.json: same saved geometry, no solver and uniform1Pa; new lower nodal-force L1 difference9.5737%,upper18.6874%; upper allocated area442.302→503.242mm² (+13.7779%). Cloth/common rigid geometry exact; native rest area agreement<2.4e-12m². | Integrate physical partial coverage rather than infer coverage from row participation/capacity; preserve true boundary constraints. | corrected in isolated geometric experiment; see repair results below | y |
| MQ-04 | medium | A zero-response point sample can remove/reallocate nonzero-force feature contributions solely through coverage status. | allocation-toggle-debug-curved-split.json: shadow removal of one exactly zero force/H row at frame12 outer2 changes total nodal-force magnitudes by0.296566N; vertexmax0.282998N. Late frame160 outer5 example0.067113N. No sampled actual curved zero-response point-appearance event had nonzero corresponding effect, so this is sensitivity evidence, not proven trajectory cause. | Validate force-field consistency when sample coverage changes; do not delete zero-force samples in production as an ad hoc fix. | corrected in isolated geometric experiment; see repair results below | y |

Controls: in40 sampled curved states, row permutations change forces by at most1.21e-14N,0.1µm rigid translations of the soft points at fixed rows/normals/response change summed nodal forces by at most1.40e-7N. Thus the observed fine-cloth tie defect was not shown to explain the curved trajectory. Fine-cloth tiny-shift diagnostic has max1.643N summed change (frame8 outer1); these tests change allocation only, not the stored constitutive response.

Unused-budget interpretation corrected: replay maximum52.86% is early frame3 outer2,33 participating vertices,11 point-covered. Lower surface later usually has nearly complete budget, whereas upper footprint still has missing representation. This statistic is neither a persistent53% loaded-area loss nor proven late-vibration cause. Constant-pressure frozen-geometry tests independently establish residual subdivision sensitivity, without reusing divergent trajectories. Fine-cloth frozen geometry also shows nonzero dependence: lower summed nodal-force difference0.471%,upper0.737%; preserving history does not remove this geometric component.

Repeatability: read-only-instrumented curved split late range4.947372mm versus earlier2.021026mm; fine cloth0.572658mm versus0.632653mm. These repeats are not bitwise same trajectories; do not subtract cross-run forces as causal attribution. Both remain moving and pass all sampled-frame rigid intersection/penetration checks; DAT accepted FP32 update errorzero. Dynamic full-regression causality is not closed. No production source/AOT, material, initialization, history update, damping, or iteration budgets changed.

Artifacts: mesh-allocation-diagnosis.html/json/png; mesh-order-counterexample.json/npz; allocation-debug-debug-{curved,fine-cloth}-split.json/npz; allocation-analysis-*,allocation-toggle-*,allocation-switch-*; mesh-frozen-{curved,fine-cloth}.json/npz; actual replay area-debug-* and geometry audits. This request collected evidence only; suggested algorithm corrections await authorization.

## 2026-11-03: authorized quadrature repair

User: “修”. Authorizes isolated experimental correction of MQ-01 through MQ-04, preserving production source/AOT, material, initial guess, PCG budget, DAT, and native constitutive/decay rules. Do not infer production adoption.
- [x] Replace transient feature-row history ownership with material-vertex / rigid-patch identity; verify identical-input permutation and within-outer candidate switches.
- [x] Compute partial coverage from mesh geometry, independent of candidate population; explicitly audit representability in the existing four-corner row interface.
- [x] Replay curved and fine-cloth regressions and established flat controls; report unresolved regressions without declaring general success.

Implementation checkpoints: the shared-history path runs native response and
native finish laws, with a sample key including cloth side. An initial assertion
correctly caught opposite-side points sharing a key; fixed before full replays.
The geometric path integrates covered basis functions and publishes their F/H
through the existing native PCG. Its first reuse-of-CSR prototype failed on
missing soft/body blocks (e.g. curved node37/body0); it did not drop the blocks.
The reference now temporarily publishes a complete BSR graph into existing
buffers and restores the native structural buffers after the solve. It still
uses the original resident PCG10/RF and local block preconditioner. This is a
CPU experimental assembly adapter, not a production performance change.

Pre-acceptance review caught two errors in the initial geometric prototype:
ContactSettings.margin is already the full distance, not radius+margin, and
infinite-plane continuation at the footprint boundary is not finite-mesh
contact. Those runs are isolated in repair-prototypes and are not acceptance
results. The corrected path integrates projected support without distance-band
area clipping, evaluates finite-patch closest points, and applies the existing
native near-distance/episode retention rule separately to sample eligibility.
Zero-force/absent candidates cannot redistribute geometric area. The replaced
native mesh responses are cleared before native assembly, avoiding cancellation
error from subtracting large assembled contact terms. The identical native
response law, local force recovery, PCG10/RF and DAT remain in use. Final runs
must use one recorded source hash and pass geometry and transfer audits.

### Repair results (completed experimental implementation, not production adoption)

MQ-01/MQ-02: stable material-point / physical-patch history replaces transient
feature-row ownership. The history-only adapter uses cloth side in its key;
the final finite-patch sampler has one canonical point/patch separation normal.
80 saved input states pass row-permutation allocation/transport checks. Native
FP32 probe on the recorded f10/o1 duplicate geometry, frozen at its anchor with
zero tangential slip/offset: unequal feature histories differ by0.09927389N;
a shared state reduces this to0.0000172838N (5743.8x), with identical Hessians.
Remaining normals differ by6.8320e-5. This is explicitly not a replay of the
original outer's unknown trial; the original0.217458N order counterexample is
retained separately.

MQ-03/MQ-04: the final allocator integrates projected material support on
connected coplanar finite rigid patches. Candidate rows, forces, activity and
history are not inputs to this integral. Zero-response row appearance/removal
therefore cannot redistribute this area. Finite closest points avoid the
rejected infinite-plane continuation. Native distance/episode retention gates
sample response separately, so active history is not clipped by an area band.
Same saved physical geometry under rigid centroid subdivision: maximum
fixed-normal unit-traction relative L1 difference5.01927e-7; an independent
zero-history, zero-slip normal-penalty evaluation with finite closest points
has maximum relative L1 difference3.02072e-5 (0.003021%). Exact half-triangle
coverage moments(7,4,7)/48 also pass. Shape and response assumptions are explicit
in the experimental contract, not silently declared an exact continuum law.

All final runs use the same recorded source hashes, original native PCG10/RF,
5outers,10ms,target initial,no line search,reference_area25e-6m², and unchanged
material/damping/penalty settings. All6 runs complete1000outers/200frames.
The final geometric path clears replaced mesh responses *before* native
assembly; no subtraction of large assembled contact stiffness remains.
Temporary full BSR publication preserves all required couplings and exactly
reconstructs the FP32 matrix in all6000 solves. It restores native structural
buffers afterward. No bulk inverse or added linear solve.

Late50-frame maximum per-vertex relative vertical range(mm):

| Scene / rigid facets | Previous mesh allocation | History only | Final geometric repair |
|---|---:|---:|---:|
| flat / original | 0.000000 | 0.025535 | 0.004787 |
| flat / subdivided | 2.027101 | not run | 0.180936 |
| curved / original | 0.826169 | 1.156016 | 0.434538 |
| curved / subdivided | 2.021026 | 1.868312 | 0.815917 |
| fine cloth / original | 0.000000 | not run | 0.000000 |
| fine cloth / subdivided | 0.632653 | 0.457802 | 0.349946 |

Flat previous controls were rerun with the immutable pre-repair allocator.
Curved/fine previous values are retained scenario-suite results. Single runs,
not a statistical repeatability claim. History-only also regressed tilted split
0.575734→1.467248mm and impact split1.155516→1.303932mm, so fixing history alone
is not claimed as a general solution. Full geometric tilted/impact reruns are
not included in the six-case final matrix.

Across1206 saved states in the6 final runs: no detected cloth-inside-rigid
vertices or cloth/rigid edge-face crossings. All7200 captured *cloth* DAT
accepted updates match the FP32 fused-update formula exactly; this is not an
independent rigid-pose update or continuous collision certificate. Polygon
coverage is finite/nonnegative with partition surplus/deficit at rounding
scale. GEOS emitted arithmetic warnings in some runs; invalid/nonfinite output
would fail the geometric checks, and no such output passed. Native force/H
values come directly from the existing FP32 response probe. Geometry is an
allowed CPU FP64 offline reference; production source/AOT is unchanged.

| id | severity | remaining finding | action | done-status | user-action |
|---|---|---|---|---|---|
| MQ-05 | medium | Full dynamics remain subdivision-sensitive after correcting the allocation field: curved0.435/0.816mm, fine cloth0/0.350mm. | Do not equate frozen-field invariance with trajectory invariance or claim zero vibration; further same-input attribution is required before general production adoption. | open | |

Artifacts: mesh-allocation-repair.html/json/png; mesh-repair-{sandwich,curved,
fine-cloth}.mp4 (201 actual saved frames each, identical camera, no exaggeration);
mesh-final-repair-source.json/status.json; mesh-repair-checks.json;
mesh-history-native-check.json; area-repair-final-* plus independent audit-*.
Pre-acceptance prototype runs are isolated in repair-prototypes and excluded
from the final table. The CPU clipping/BSR adapter provides no GPU performance
claim. The original native records/calibrated_reference_area in geometric-run
JSONs refer to disabled feature responses and are not physical load diagnostics;
quadrature_records contains the actual assembled geometric-sample loads.
### Mesh repair: matrix-publication control (2026-11-03)

Completed three additional 200-frame subdivided cases with the immutable old
allocator and old feature history, changing only to the geometric experiment's
BSR publisher. This includes FP32 symmetrization, block ordering and local
inverse reconstruction. Original native PCG10/RF and all physical parameters
remain unchanged.

| Subdivided scene | Previous native publication [mm] | Reference publication only [mm] | Full geometric repair [mm] |
|---|---:|---:|---:|
| flat | 2.027101 | 0.364568 | 0.180936 |
| curved | 2.021026 | 2.563958 | 0.815917 |
| fine cloth | 0.632653 | 0.483080 | 0.349946 |

Metric is the same late-50-frame cloth-relative vertical peak-to-peak range.
All three controls complete; no saved-state cloth/rigid intersections and no
recorded cloth DAT update discrepancy. These are individual trajectories,
not statistical estimates. Publication alone substantially changes motion,
especially the flat case. Therefore the earlier before/after motion decrease
cannot be attributed solely to history or geometric area repair. Frozen-input
tests prove those two discrete defects are corrected; MQ-05 remains open.
This supersedes any interpretation of the table as isolating the cause of
all dynamic improvement. Control files: run_mesh_transfer_control.py,
mesh-transfer-control-status.json, area-repair-transfer-*, audit-repair-transfer-*.

### Tilted repair video follow-up (2026-11-03)

User requested the tilted-scene video. The previous repair matrix omitted this
scene. Run the unchanged final geometric allocator for both original and
subdivided rigid meshes, 200 frames each, with the existing 5x10 settings.
Render actual saved trajectories against the retained pre-repair mesh allocator
with the same camera and no deformation magnification. No production changes.

Completed both tilted runs (200 frames, unchanged verified repair source).
Late relative vertical range: original facets 0.027198 -> 0 mm; subdivided
facets 0.575734 -> 0.197707 mm. Saved-state cloth/rigid intersections and
recorded cloth DAT update errors are zero. Single runs; the allocation and
reference matrix-publication effects are not separately isolated here.
Video: results/native-force-recovery/mesh-repair-tilted.mp4, 201 saved frames,
30 fps, 0.3x speed, cloth only, original scale. Source trajectory hashes are
in mesh-repair-tilted-video.json; code hashes in mesh-tilted-repair-source.json.

### Efficient implementation assessment (2026-11-03)

Request: evaluate an efficient implementation of repaired contact allocation.
Scope: read-only code/workload assessment and proposal; no production algorithm
changes. Inspect geometric_quadrature, MeshCoverage, native contact publication
and assembly. Separate oracle overhead from mathematical integration cost.

- [x] Measure representative saved-state work and storage sizes.
- [x] Identify reusable topology, history, assembly and scheduling.
- [x] State exact-versus-approximate alternatives and validation requirements.


Assessment evidence: `results/native-force-recovery/mesh-efficiency-assessment.json`
and `mesh-cost-{sandwich,tilted,curved,fine-cloth}.txt`. Read-only replay at saved
frame 180, subdivided meshes, using MeshCoverage.integrate with infinite normal
coverage extent as in the final reference. Active counts are median/max across
all recorded outers, not frame-180 counts. Bbox candidate/interior counts are
pre-competition workload estimates, not counts of nonzero final clipped areas.
CPU cProfile timings include Python/profiler overhead and are NOT GPU estimates.

| scene | cloth triangles | physical patches | dense sample slots / median active | all triangle-patch pairs / bbox survivors | fully interior / boundary candidates |
|---|---:|---:|---:|---:|---:|
| flat | 200 | 12 | 1452 / 146 | 2400 / 354 | 234 / 120 |
| tilted | 200 | 12 | 1452 / 146 | 2400 / 328 | 232 / 96 |
| curved | 200 | 15 | 1815 / 152 | 3000 / 407 | 36 / 371 |
| fine cloth | 800 | 12 | 5292 / 541 | 9600 / 1256 | 962 / 294 |

A dense FP32 matrix alone is 0.536 MiB for the 121-vertex cases and 6.799 MiB
for the 441-vertex case (375 and 1335 scalar DOFs respectively). The reference
extracts/reconstructs it each outer, copies multiple buffers to/from CPU and
recomputes local inverse blocks. None is intrinsically required by area
quadrature. Profiles also show thousands of GEOS/Python calls per replay; these
are oracle overhead, not evidence for GPU cost of polygon arithmetic.

Recommended implementation proposal (not adopted or authorized as production):

1. Model loading owns stable physical-patch IDs, boundary topology, a convex
   partition for nonconvex/holey patches, cloth rest areas and vertex incidence.
   Compute polygon unions once, not each outer. Preserve the original parent
   patch ID across convex pieces so artificial split edges cannot split history.
   Under nonsingular 6D rigid or ABD affine motion topology remains reusable;
   plane metric, normals and nearest-point distances must be updated correctly
   under affine deformation. Generic deforming opposing FEM surfaces cannot be
   assumed to preserve initial coplanarity; that generalization is unverified.
2. Contact geometry owns the conservative coverage worklist and sparse physical
   sample slots. Reuse existing BVH query/topology machinery and persistent slot
   allocation, not a second global all-pairs scan or vertex x patch array.
   Existing near VT/EE candidates are only seeds: force eligibility, whole cloth
   support and competing projected patches are different sets. Because the
   oracle has unbounded normal coverage, pruning solely with the native margin
   is NOT proven equivalent. A conservative support/competitor query and a
   same-input comparison to the full oracle are prerequisites for sparse work.
3. A triangle/patch work item evaluates coverage directly in material barycentric
   coordinates. Convex clipping uses scalar half-plane tests and analytic first
   moments, avoiding per-item general polygon objects and inverse matrices.
   Fully contained triangles contribute rest_area/3 per vertex only after
   verifying visibility and ownership against competitors. Boundary pieces are
   clipped and their three moments reduced to the persistent vertex/patch slots.
   Convex decomposition preserves integration when pieces have disjoint interiors;
   competing patch lower-distance regions still require proper subtraction or
   partition. They cannot be ignored on curved surfaces. Large/nonconvex work
   needs bounded work queues with explicit capacity handling, never silent loss.
4. Reuse native warmstart, response and recovery. Publish area-scaled F/H once
   through ContactAlgo.publish_contact_inputs into native numeric_slots and
   incidence/assembly, before assembly. Do not first assemble and zero/remove
   old responses. Geometric sample endpoints may create new vertex/body
   couplings: register them using native topology generation; do not assume all
   old VT/EE matrix entries exist. No dense matrix extraction, BSR republisher,
   extra local inverse or extra PCG is required. For initial implementation,
   represent a physical rigid point with the existing affine endpoint layout;
   a later body-local point endpoint can reuse 6D/12D Jacobian routines without
   inventing a separate solver. Sample history owns pressure-equivalent values;
   force recovery uses the same frozen area's scaling throughout one outer.
5. Schedule coverage reduction before response publication: realistically at
   least a producer/reduction boundary and a response stage, not a claim that
   everything fuses into one launch. Reuse existing prefix/slot capacity where
   possible. Full-interior certified moments and static boundary topology are
   cacheable. Boundary numeric areas and nearest-owner assignments cannot be
   reused merely because contact IDs persist; relative motion changes them.
   Neither reuse nor compaction may alter native zero-force/history rules.

Alternative assessment:
- Port current dense Shapely workflow literally: reject; GPU port alone leaves
  global work, redundant state and a separate assembly path.
- Sparse analytic clipped coverage with native response/assembly: preferred;
  preserves the stated reference integration if candidate completeness,
  competition and moment arithmetic are verified. Curve/boundary cost remains.
- Fixed point samples instead of clipped coverage: potentially cheaper, but
  changes integration and can introduce boundary sampling jumps. Not an
  equivalent optimization and not recommended as an unannounced shortcut.
- Cache an entire frame's weights without geometric validity tests: reject as
  an equivalence-preserving optimization; it introduces lag in force allocation.

Validation/order: first remove the reference publisher confound by using native
assembly with replayed sample F/H. Compare same-input assembled operator, rhs,
local inverse, displacement and recovered force. Then implement conservative
sparse GPU coverage and verify per-body/vertex area moments and normal load
against the offline oracle under candidate permutation, facet subdivision,
partial coverage, curved competitors and nonconvex boundaries. Finally measure
GPU geometry/history/response/assembly/PCG/recovery, total frame time, buffer
traffic and launch counts on sparse/dense frames; run actual motion/collision
checks. No FPS estimate or promise of parity with old contact is supported yet.
Assessment complete; production implementation and performance validation remain
unperformed. Existing MQ-05 dynamic limitation remains open.

### Near-static allocation direction (2026-11-03)

User prefers near-static allocation or preventing large tessellation sensitivity.
Review: surface_quadrature.py already tested fixed nodal areas on planar patches,
but selected existing candidate rows, retained true boundary features, and was
not a general independent sample implementation. The later MeshAreaPartition
introduced candidate-dependent residual area allocation; do not repeat it.

Proposed direction, not implemented/adopted: fixed material quadrature positions
and rest-area weights; opposing mesh triangles locate the geometric contact only,
not independent pressure samples. Internal coplanar retriangulation must not
change sample identity, history or total weight. Keep dynamic closest geometry
and native response/activation; eliminate dynamic support-polygon clipping and
candidate-budget redistribution. Start with existing cloth vertices and lumped
rest area, rather than adding sample density without evidence. Physical sharp
features/multiple simultaneous contacts require explicit ownership; one global
nearest triangle is not valid for arbitrary nonconvex/folded surfaces. Preserve
all DAT geometric constraints; retaining EE collision constraints alone does not
prove point quadrature supplies adequate edge reaction. Narrow supports and
edges therefore remain required accuracy checks. Additional fixed material
samples may improve boundary resolution but are a separate discretization choice,
not free equivalent optimization. Rigid surface retriangulation and cloth mesh
refinement are distinct validation axes. Existing fixed-planar tests support
feasibility only; this proposed generalization has not been run.


### Fixed material quadrature implementation (2026-11-03)

User: do the near-static scheme. Isolated experiment, no production adoption.
- [x] Implement fixed nodal weights and vertex/body history for convex bodies.
- [x] Validate same-input geometry/force under identical-surface subdivision.
- [x] Run tilted/curved/narrow support original/subdivided 200-frame cases.
- [x] Audit geometry, motion, reaction and produce matched videos/results.


Fixed-material experiment results: static_quadrature.py implements a fixed
vertex/body slot and fixed rest-area weight, with precomputed finite planar
boundary polygons and dynamic nearest-surface queries. Model-load convexity
scope is checked; this is 6D only. All native DAT constraints remain; boundary
EE forces are replaced, not retained with duplicate area. Native response,
pressure transport, recovery and the prior reference BSR publisher are reused.
The test runner selects the class without modifying the hashed geometric driver.
Production source/AOT unchanged. No GPU speed claim.

Nine frozen states (f10/100/180, tilted/curved/edge): identical weights, closest
point max error6.534e-9m, distance error6.548e-9m, normal difference5.307e-6,
native force L1 relative difference<=0.00019104 (0.019104%), maximum absolute
summed force difference0.00083762N, tangent difference0. History is identical
in each pair; trial has a prescribed nonzero increment. These checks are not
full nonlinear equilibrium tests. Initial validation mistakenly reconstructed
patch topology from rounded moving coordinates rather than rest geometry and
failed its polygon check; the test was corrected to model-load construction,
matching the implemented algorithm. No runtime tolerance was relaxed.

All six full runs complete200frames/1000outers with unchanged code hashes.
Fixed sample slots242 versus dynamic patch slots1452 (planar) /1815(curved).
Area sums are constant in all1000outers; active max146 except narrow102/107.
Native zero-force/episode activation remains dynamic.

| scene / facets | previous allocation [mm] | dynamic coverage [mm] | fixed area [mm] |
|---|---:|---:|---:|
| tilted / base | 0.027198 | 0 | 0.016976 |
| tilted / split | 0.575734 | 0.197707 | 0.336804 |
| curved / base | 0.826169 | 0.434538 | 0.484967 |
| curved / split | 2.021026 | 0.815917 | 0.562878 |
| narrow / base | 0.600501 | not run | 0.579942 |
| narrow / split | 1.453902 | not run | 1.175413 |

Metric: late50frame max nodal vertical peak-to-peak relative to cloth mean.
Single trajectories, not significance estimates. Dynamic/static share the
reference matrix publisher; previous allocation uses native publication, so
the entire old/static difference is not an isolated allocation effect.
All saved-state cloth/rigid intersections are zero. Recorded cloth DAT update
and matrix publication errors zero. Impactor footprint keeps>=25clothvertices.
Narrow-support final shape differs visibly; no claim of correct edge reactions
or zero vibration. The measured pre-solve impactor normal loads vary widely
(roughly0.37–4.55N in magnitude) and are not final recovered/converged loads.
Do not describe nonpenetration as proof of force balance. Full dynamics remain
subdivision-sensitive despite fixed integration weights; MQ-05 remains open.

Artifacts: static-quadrature.html, static-quadrature-report.json,
static-quadrature-source.json/status.json/checks.json,
area-static-*, audit-static-*, static-quadrature-{tilted,curved,edge}.mp4.
Videos use201savedstates, same camera/scale, boxes hidden, 0.3x playback;
source hashes accompany every video. Scope remains an isolated convex-body
experiment; general nonconvex, soft-soft, ABD and efficient production kernels
are not implemented or validated.


### FBA comparison after user acceptance (2026-11-03)

User explicitly accepts the remaining static-quadrature motion and requests an
FBA comparison. This supersedes using residual motion alone as a failure gate
for the tested static allocation. Generalization/performance remain separate.
- [x] Compare identical tilted/curved/narrow meshes, original/subdivided, 200 frames.
- [x] Match dt, initial geometry/mass/inertia, cloth mass/Lame/physical bending.
- [x] Report late relative range, second-difference RMS and physical penetration.
- [x] Produce side-by-side videos; do not assume FBA is more oscillatory.
Native FBA fork is clean at0d6bb6f; no algorithm edits are authorized/needed.


Results: all six identical-mesh FBA cases and six exact-box representation controls
completed 200 frames; six separately labeled non-PD adapter controls completed.
Flat native-box and mesh setup controls also completed. Initial coordinates match
within1e-7m; prescribed masses/inertias asserted. FBA fork remains unmodified.
Curved base/split late ranges [mm]: Vertex .484967/.562878; FBA meshes
.400868/.533290; FBA exact upper-box .413575/.632144. The last control retains
at least20/25 projected impactor cloth vertices. Maximum physical vertex
penetration is1.457616/.680213mm (see JSON for exact split value), versus0
for Vertex saved states. Same-mesh FBA curved impact penetration is5.745/5.746mm.
Tilted/narrow native FBA cases lose support; late near-zero motion on the ground
is excluded from stability ranking. Non-PD controls likewise do not establish
universal superiority. Flat primitive control late range .115116mm, physical
vertex penetration .500342mm. No parameter tuning, no production/AOT changes.

Published fba-static-comparison.html/json and three synchronized six-panel
videos; checked final curve image and movie frame counts. Full individual
saved-frame geometry audits include trajectory hashes, support loss, intersections,
centroid displacement, impact/late second differences and late motion. Remaining
static motion is user accepted; no claim of exact equilibrium or all-scenario
FBA superiority follows from this comparison.

User follow-up correctly identifies Delassus-diagonal contact scaling as a
possible explanation. Source kernels.py:2196-2231 uses p=dt² W_ii, lambda=f/dt²,
so the FB force argument p lambda=W_ii f, corresponding to inverse-compliance
scale1/W_ii. This enters the FB linearization, not merely the Krylov
preconditioner. Finite-iteration behavior can depend on this scale even though
positive FB scaling preserves complementarity zeros. Default gamma=.01 changes
Newton diagonals, not the residual law. Current runs do not isolate these scales
against Vertex's normal penalty; do not attribute observed motion solely to FB
versus AL or claim FBA must have lower effective stiffness without measurement.

### Franka static quadrature validation (2026-11-03)
User requests one Franka run following acceptance of static allocation.
- [x] Run recorded full double-fold1260frames,dt1/120,5outer×PCG10,RF,8DAT,ABD/joints,line search enabled,targetinitial.
- [x] Extend isolated reference adapter to affine body coordinates and fixed mesh material points; keep production solver and controller unchanged.
- [x] Check affine point Jacobian, sparse matrix publication and post-line-search force recovery; publish trajectory/video and input/AOT hashes.


Full run completed1260frames/6300outers without solver failure. Grasp/fold outcome
FAILED: atframe300 native cloth maxheight210.786mm versus static0.512mm;
frame960 native207.588mm versus static2.466mm. This does not revoke user acceptance
of the earlier wide-support scenes; it extends evidence to small-finger grasping.
Same input hashes and AOT manifest as verified native baseline. No production edits.
Reference area25e-6m² retained, native planes/soft-soft/material/controller retained.
Native line search receives temporary static rows with pressure state converted to
integrated-force units; original history is restored afterward. Recovery uses the
post-line-search displacement. All sparse matrix publication checks have zero error.
60 affine checks: saved vertex map maxerror8.333e-8m; finite-difference direction
maxerror1.127e-12m. Full video315frames/30fps, native versus static, checked frame300.

Concrete coverage witness frame820/rightfinger: fingervertex→clothtriangle
0.0088mm versus nearestclothvertex→finger1.0227mm, beyond1mm entrymargin.
Closest cloth barycentric coordinates(.233,.637,.130), so contact is inside the
triangle, not at a cloth sample. This proves vertex-only coverage is incomplete;
not a one-variable causal attribution for the entire trajectory. Sparse reference
publication reorders sums; no production timing claim. Fixed area precomputation
remains viable but replacing all VT/EE support with only cloth vertices is not
validated for Franka.

| id | severity | finding | evidence | suggested action | done-status | user-action |
| --- | --- | --- | --- | --- | --- | --- |
| MQ-06 | high | Cloth-vertex-only static sampling does not cover small-finger contact regions; full Franka grasp fails. | results/native-force-recovery/franka-static/summary.json, geometry-audit.json, comparison.mp4 | Retain precomputed area, evaluate a surface sampling/support scheme that covers triangle interiors before production adoption. | open | |

Sampling visualization (2026-11-03): saved frame820 actual triangle121/122/162,
finger vertex1974, nearest cloth sample163. User rejected the crowded wireframe
view; simplified to one actual triangle, three vertex samples and the interior
finger witness. `franka-static/sampling-simple.html` and PNG show the projection,
not an exaggerated gap. Areas are lumped rest areas; they do not add force samples.
No simulation or production changes; coverage finding MQ-06 remains open.

### Correct Franka static-weight experiment scope (2026-11-03)
User explicitly rejects deleting/replacing native VT/EE force rows and requests repair.
- [x] Remove the Franka adapter's vertex-only contact replacement and custom histories/BSR publication.
- [x] Preserve every native contact row, geometry, identity, history lifecycle and DAT constraint; change only shell/body area weights.
- [x] Verify unchanged rows/history, positive scales, force/Hessian/line-search/recovery unit consistency on identical inputs.
- [x] Re-run full Franka 5x10, original controller/target initial/ABD/DAT8/line search, publish video and actual outcome.
The previous vertex-only Franka run is INVALID as a static-weight-only comparison.
MQ-06 diagnoses the replacement discretization, not failure of static weights.
The earlier six-scene vertex-quadrature results likewise do not validate retaining
native VT/EE with static weights. Do not transfer their acceptance to this repair.

User explicitly reiterates tessellation invariance during repair.
- [x] Same-input force-distribution and contact-matrix invariance under original/reversed/subdivided rigid faces: repaired shared-area candidate passes below; the independent-row candidate failed.
- [ ] Entire nonlinear trajectories remain sensitive to subdivision in boundary cases; do not claim full invariance or promote automatically.

Verification: all1260frames completed with native controller/target/5x10/ABD/DAT8/RF/line search.
Frame300 cloth maxheight209.366mm versus native210.786mm; frame960208.347mm
versus207.588mm. Video confirms restored lift, not full new acceptance of area law.
The entire1260-frame unity-weight control is bitwise identical to the existing
native baseline (max coordinate difference0). This removes the former sparse
publication/custom-history confound.18 sampled outers verify all contact IDs,
weights,normals,history and numeric-slot lists unchanged; positive scaling of F,H
and exact restoration after line-search unit conversion. Independent checks cover
VT in both directions,EE,PP and fully soft rows; homogeneous native response
relative difference2.957e-11. Production source/AOT unchanged; input hashes checked.

Frozen physical flat surface: cloth0.0109m, lower box top0.0105m, positive geometric
separation0.4mm, identical geometry and unit pressure. Original/flip/refined native
rows138/153/178 (EE11/21/33). Total normal forces3.016666/3.466666/4.249999mN;
flip+14.917%, refinement+40.884%. Nodal-force relative L2 changes1.0303/1.1361.
This is a direct failure of simple per-row interpolation of static nodal areas,
not trajectory, PCG or gap error. No production adoption; static weighting remains
unfinished. Existing vertex-only wide-support results cannot validate this law.

| id | severity | finding | evidence | suggested action | done-status | user-action |
| --- | --- | --- | --- | --- | --- | --- |
| MQ-06-repair | high | Earlier Franka experiment replaced native VT/EE response rather than only weighting it. | franka-static-vtee/report.json, unity-control.json, units-check.json, comparison.mp4 | Remove custom geometry/history/matrix replacement and retain native rows. | done | y |
| MQ-07 | high | Static nodal-area interpolation repeats area across overlapping native rows and fails tessellation invariance. | franka-static-vtee/tessellation.json; +14.9%/+40.9% total unit-pressure force | Develop allocation among native rows respecting the same physical area, validate force distribution before adoption; do not delete VT/EE support. | done for same-input allocation; end-to-end issue tracked as MQ-08 | user requires tessellation invariance |

User requests solving MQ-07. Implement shared nodal-area budgets with all native
VT/EE retained, no extra solve or history owner. Verify flat/skew frozen cases,
then original/flip/refined sandwich and full Franka. Candidate independent weights
remain historical negative evidence. Do not call arbitrary force-history/operator
invariance proven by a constant-traction check.

### Shared-area repair verification (2026-11-03)
Implementation SHA256 c458b80e586734fed73e43ff166aa7360a74bf2c6dc54e84faa48a719f2c4d9d.
Report/video: results/native-force-recovery/franka-area-budget/index.html.
Production source and native AOT were not modified by this repair.

Three concrete defects corrected:
1. Independent native rows each consumed a full interpolated area.
2. Artificial internal coplanar diagonals produced duplicate tilted point-edge
   forces; zero their extra physical measure while keeping collision/DAT rows.
3. Counting duplicate nodal representations in the feature denominator reduced
   nearby EE allocations. Count one nodal sampling slot, then split its remainder.
Native true VT/EE support remains. Static rest areas/topology; dynamic local overlap
reductions. Force, tangent, line-search work and recovered-history units are matched.

Same-input tests: flat original/flip/refined, cloth rotated17 degrees, tilted,
curved faceted, and edge original/split. All coordinates match between each arm.
Maximum unit-pressure nodal-force relative change 1.2241e-5, full3N contact Gram
1.7311e-5, both inside coordinate-roundoff bounds. Actual native weighted tangent
relative change <=2.1463e-8; native force relative change <=1.9923e-4 (raw values
saved, do not equate the unit-pressure bound with an actual force-error bound).
The negative independent-row control uses the same active-only pressure field and
still produces +14.9%/+40.9% total load under flip/refinement, with large nodal
force differences. Figures show force/rest-area under the same1Pa field.

Unit tests: retained VT both directions,EE,PP,soft rows; exact F/H scaling,
zero-area recovery, exact LS history restore; response homogeneity2.9566e-11;
repeating nodal rows1->7 leaves feature allocations unchanged. Final-version unity
control is bitwise equal to native for all1260Franka frames (zero max difference).
Full Franka5x10/target/ABD/DAT8/RF/line searchON completed. Both lifts visible at
frames300/960:208.932/207.789mm versus native210.786/207.588mm. Finalmax33.792mm
versus26.129mm: do not call the full fold shape identical. Video315frames,30fps,
stride4,real time; input hashes match the final saved trajectories and native AOT.

All9scenario runs completed200frames at10ms,5x10,RF,line searchOFF. Flat original,
flip,refined late relative ranges0.00545/0.02295/0.01182mm. Tilted0.0135/0.3897mm;
curved0.8293/0.8000mm;edge0.5603/1.5277mm. Finalcloth RMS differences original to
split:tilted0.3019mm,curved0.1504mm,edge0.5260mm;maximum whole-sequence vertex
differenceedge4.0135mm. These are real remaining trajectory differences, not a
failed constant-pressure identity and not proven to arise from any single cause.
Do not infer general history/trajectory invariance from the frozen tests.

| id | severity | finding | evidence | suggested action | done-status | user-action |
| --- | --- | --- | --- | --- | --- | --- |
| MQ-08 | medium | Same-input weighting is now insensitive to tested retriangulations, but finite-iteration boundary trajectories still differ. | franka-area-budget/scenarios-extended.json; edge late0.5603/1.5277mm, finalRMS0.5260mm | Keep explicit end-to-end limitation; identify the first different native history/contact state before changing any further algorithm. | open | original requirement: tessellation invariance |

Triangulation videos requested2026-11-03: franka-area-budget/tessellation-videos.html contains flat(original/flip/refined), tilted, curved and edge(original/split). Rendered existing final-version trajectories, no simulation changes. Each201frames at30fps,10ms simulated step,0.3x playback; identical within-case cameras and unit deformation scale. Main view hides boxes; inset renders upward-facing support triangles reconstructed and checked against saved frame0 positions. Saved trajectory SHA256 recorded per video;201-frame streams verified.

### Investigate rejected dynamic result (2026-11-03)
User rejects the visible vibration in the retriangulation videos and asks to investigate.
- [ ] Reproduce actual saved cases/configuration; distinguish motion onset and late jitter.
- [x] Measure per-outer contact rows, scalar area changes, physical row forces and accepted/trial displacement; decompose area changes from native-response changes.
- [x] Test a targeted same-input intervention before assigning causality; do not infer stability from frozen constant-pressure tests. The force discontinuity is isolated; dominant trajectory cause remains unproved.
Scope: diagnostics and isolated ablations only; no production changes. Apply the mathematical-algorithm-development workflow already in use. MQ-08 remains open; previous broad repair claim withdrawn.

#### Diagnostic results, 2026-11-03
All controls completed 200 frames. Same configuration/source did not reproduce
the saved trajectory bitwise: unobserved repeats have late peak-to-peak
0.941954/0.682586mm versus observed0.915716mm; maximum position deviations from
saved run3.406/2.855mm versus observed1.574mm. Do not attribute divergence solely
to instrumentation, and do not rank close cases from one run.
Curved split late motion / second-difference RMS (mm): current noLS
0.915716/0.095270; LS3.937811/0.593546; unity noLS0.494765/0.065766; unityLS
1.009473/0.135595; all-row budget0.831118/0.150234; no-feature-filter
0.681032/0.077021. Edge current noLS1.442675/0.022030; LS5.815356/0.564974.
Unity also removes feature filtering, so is not a pure area-normalization control.

Exact force-change decomposition verified each outer. Late area-change projection
onto total force change=-0.28394, raw-response/interpolation=1.26498, row changes
=0.01896. Thus a large area term alone does not establish it as the excitation.

Frozen-input intervention on actual frame150/outer2: activating existing zero-force
row key(86,1430) with raw force1e-6N changes three other loaded-row areas. Largest
cloth node force change0.0811606N; full nodal change norm0.0971761N. At1e-8N,
the changes remain0.0811612/0.0971766N. Area oracle absolute error1.37618e-7.
This proves discontinuity of force-dependent budgeting, not the dominant cause
of the trajectory. All-row budgeting eliminates this specific frozen-input jump
but does not eliminate motion in the full run. No production/AOT modifications.
Evidence: franka-area-budget/motion-audit.html, motion-audit/*.json and *.npz;
audit_area_budget_motion.py and audit_budget_continuity.py. Original video page
is now explicitly marked not passed. MQ-08 remains open.

| id | severity | finding | evidence | suggested action | done-status | user-action |
| --- | --- | --- | --- | --- | --- | --- |
| MQ-09 | high | Force-active-only area budgeting makes physical nodal force discontinuous when a row activates. | motion-audit/continuity.json, real frame150/outer2; tiny input produces finite0.081N single-node force jump | Replace force-dependent membership with a continuous geometric measure; prove continuity and recheck full scenarios before adoption. All-row diagnostic alone is insufficient. | open | |

### Same-input old/new force and stiffness comparison (2026-11-03)
User requests comparison after rejecting a premature conclusion about abandoning weights.
- [x] Capture identical geometry/state inputs at multiple outers in the curved and edge cases.
- [x] Compare old fixed material samples versus native VT/EE area budgeting: full cloth contact matrix, nodal forces, local stiffness concentration and coverage.
- [x] Separate common prescribed constitutive state from native historical forces: histories have different row identities and cannot be called identical without a mapping.
- [x] Report actual differences and whether they support an excessive-stiffness explanation; no production changes or parameter tuning.

Comparison evidence: franka-area-budget/weight-comparison.html and weight-comparison/
comparison.json/.npz, row-support-breakdown.json, shared-node-modes.json, native-response-check.json.
Captured30 inputs: curved/edge, frames10/50/100/150/180, outers1/3/5. Both arms share
anchor/trial/old coordinates, kn1600, radius0.5mm, friction1.5, native offset formula,
zero multiplier, episode1 and geometric near eligibility (no history persistence).
Old one-point-per-node/body sampling versus unchanged current VT/EE geometry and
area formula. Actual observed native historical F/K saved separately, not compared
to fabricated old histories. Cloth contact submatrix with rigid motion fixed.

Across30 inputs, current max nodal stiffness / old max =0.869132..1.000000043.
Trace ratio curved0.892390..1.438501, edge1.037533..1.477778. Maximum ratio at
a node active in both arms1.755065. No uniform increase in peak stiffness.
Curved frame150outer5: supported nodes48->84; max node stiffness4266.67->4075.30N/m;
trace+19.2746%; max node force difference0.0158375N. All36 new nodes supported
through multi-soft-corner rows;96.37% of added diagonal stiffness from two-soft
corners,3.63% from three-soft corners. Shared-node vertical contact quadratic-energy
ratios0.472681..1.735340. Old cloth block is node-diagonal; current block has
nonzero cross-node contact terms (off-node Frobenius4414.52N/m in this snapshot).
Edge frame150outer1: supported77->99, max nodal stiffnesssame2133.33N/m,trace+3.7545%;
max node force difference1.63059N, all22 extra nodes supported by two-soft-corner rows.

Native response cross-check on both arms/curved/edge atframe150outer5: max force
component error2.01925e-5N, max relative matrix error3.62395e-8. Initial arbitrary
10microN force assertion failed; recorded the raw error and verified against
weighted-coordinate forward-roundoff bound instead. Matrix/activation agree.
Offline FP64 accumulation does not change production precision.

Conclusion: weights do not reproduce the old sampling's support or contact operator.
Some directions are softer and others harder; preserving summed area does not
preserve the full stiffness matrix. This isolates an operator difference, not yet
a causal attribution of trajectory vibration. MQ-08/MQ-09 stay open.

### Feature-class add-back (2026-11-03)
User asks to trace vibration by adding contacts back to the old point-only path.
- [x] Re-run the unchanged point-only baseline on current code/AOT.
- [x] Independently add strict canonical EE, reverse VT, and boundary VE; add all.
- [x] Conserve area when adding features; verify scaled F/H and recovery units.
- [x] Compare full200-frame motion with identical5x10,dt10ms,RF,DAT,LSoff.
No production modification. Canonical boundary rows are reported separately from
strict EE/VT because deduplication loses original query provenance.

Evidence: `results/native-force-recovery/franka-area-budget/feature-addback.html`,
raw trajectories and `feature-addback/summary.json`. Original StaticQuadrature vs
wrapper point baseline: all201 positions bitwise equal. EE and reverse VT repeats
also bitwise equal. Conserving arms have zero nodal budget discrepancy and zero
recorded BSR transfer discrepancy. Native force/H and response coefficients use
the same area ratio; recovered force is divided by that ratio before native
history update. Original point recovery uses its remaining area and the original
recovery routine. No line-search scaling is involved (LSoff).

Late50-frame relative-height second-difference RMS (mm), point/EE/VT/VE/all:
curved .03602846/.09769108/.09103249/.09152263/.12463592;
edge .05325723/.01828201/.02229446/.03411171/.02006871.
Curved added feature activation begins frame3 outer1; trajectories match baseline
through frame2 and first differ at frame3. Conserving the area does not conserve
the contact matrix or its action on each cloth deformation mode.

Deliberately over-budget diagnostic: retain all original point weights and add
the same feature allocation. Curved EE RMS .08100370mm; all .10274559mm, still
2.25x/2.85x point baseline. Thus stealing weight from original point support is
not the sole explanation. These over-budget controls are not proposed fixes.

The curved add-back intervention reproduces increased rapid motion, but the edge
counterexample disproves a universal attribution to EE/VT. Feature-force spatial
distribution, cross-node operator terms, and activation changes remain bundled.
This is a diagnostic result, not a verified production remedy. MQ-08/MQ-09 remain
open; no production behavior or acceptance status changed.

### Missing flat-support add-back control (2026-11-03)
User asks why the planar baseline was omitted and requests that test.
- [x] Run flat support with original point response and separate EE, reverse VT, boundary VE, all add-backs.
- [x] Keep the existing 200-frame, dt10ms, 5x10, RF, DAT, LSoff setup and unchanged feature filtering.
- [x] Report actually active added rows, measured motion, and matched-camera video.
This extends the existing diagnostic contract to flat geometry without changing production.

User steering: adding identical contacts repeatedly can also change the motion.
The previous add-back is not sufficient to identify cross-node coupling as causal.
- [x] Flat point rows duplicated twice with weights split; independent histories.
- [x] Same duplicate rows with full original weight per copy (double area diagnostic).
- [x] Compare complete trajectories; measure duplicate-history equality and report
  the counterexample without attributing the result solely to EE/VT coupling.

Flat results (late50frames, relative-height second-difference RMS mm):
point .01265259; EE .02075601; reverseVT .02173168; VE .01342724; all .01713930.
Maximum added force-active rows EE42, VT6, VE2; first addition frame11 outer3
for each arm, first differing saved frame11. Original box dimensions retained;
all box triangles split into three coplanar triangles, matching prior controls.
Same source/AOT, material,dt10ms,5x10,RF,DAT,LSoff. Area budget and BSR transfer
checks pass. Matched-camera 201-frame flat.mp4 and flat-duplicates.mp4 produced.

Duplicate controls: original point samples repeated twice with independent
histories. Half-weight copies RMS .01696729mm, max local range .33357087mm;
full-weight copies RMS .01676437mm, range .31150413mm. Both duplicate histories
and responses remain bitwise equal over all1000outers. Half-weight trajectory
first differs from original at frame4 by2.7939677e-9m; full-trajectory maximum
coordinate difference .0007309401m. This comparison is not an acceptance gate.

Read-only same-input oracle merges duplicate responses before FP32 accumulation
and compares against separate duplicate accumulation. Maximum matrix discrepancy
.578125 (relative2.49006e-6), RHS .00016784668 (relative5.03305e-6); relative
values use maximum absolute entry, not a condition-number bound. The instrumented
200-frame trajectory is bitwise equal to the earlier half-weight duplicate run.
This identifies a numerical accumulation difference, not proof that it alone
causes later vibration. The exact-arithmetic duplicate-half equation is unchanged.

User's objection is supported: flat all-feature roughness .0171393mm is nearly
the same as duplicate-half .0169673mm. The previous add-back trajectory increase
alone does not identify cross-node coupling as the cause. Neither the doubled
area nor the conserved-area duplicate control supports a unique stiffness-based
causal conclusion. Earlier operator differences remain facts, causal attribution
remains unresolved. MQ-08/MQ-09 stay open. Production unchanged.

### Recover the actual large-jump baseline (2026-11-03)
User: find the old large, frequent jumping; the feature-addback cases do not reproduce it.
- [x] Locate original videos, trajectories, scripts, configurations and available source/AOT provenance.
- [x] Distinguish old nonlinear AL/anchor history from target-initial linear-recovery baseline.
- [x] Replay the relevant unchanged baseline if runnable; compare archived coordinates, not just small roughness ratios.
- [x] Show original large motion and state precisely why recent controls differ.
No production changes or new weighting formulation authorized.

Located two historical versions, not interchangeable:
1. `results/fb-native-lifecycle/native-stiffness-baseline.npz`, archived nonlinear
   AL / anchor initial, 200frames. Late range3.985969mm, maximum single-frame
   relative-height jump2.906136mm, 47/49 late transitions have some vertex >.5mm.
   Re-rendered only; no claim that its old source/AOT was restored or rerun.
2. `results/native-force-recovery/area-baseline.npz` and `sandwich-current.npz`,
   target initial / native linear force recovery, original8vertex12triangle boxes,
   reference_area0,dt10ms,5x10,RF,LSoff. Late range2.481948mm, maximum frame jump
   1.600462mm,23/49 late transitions>.5mm.

Minimal native replay `recover_large_jump_baseline.py`: 200frames completed;
all201 full position arrays BITWISE IDENTICAL to both archives, max error0.
No algorithm adapter, material changes, AOT rebuild or production modifications.
Contact area source/recovery source/manifest SHA256 match saved area-provenance.
Native compute loop .635s; this is not a controlled performance comparison.

First attempted replay using evolving `area_ablation.py` failed in obsolete
read-only incident-triangle instrumentation (index1365 exceeds200clothtriangles).
This produced no complete trajectory and is excluded. Rather than alter production
or repair that unrelated audit, the minimal replay uses only original scene and
Simulation.step and matches archived coordinates exactly.

Recent flat point baseline: late range .183930mm,max jump .143092mm,0/49>.5mm.
Recent flat point+all: range .247913mm,max jump .169563mm,0/49>.5mm.
Thus neither reproduced the target large-motion baseline. The recent experiments
subdivide every face of both boxes and substitute point sampling/history/assembly
before selective feature add-back; the native baseline has original meshes and
full native contact response/history with unity weights. They are not controlled
one-variable replacements of the original. This task locates/replays the baseline;
it does not resolve MQ-08/MQ-09 or establish a causal mechanism.

New four-way synchronized video `large-jump-baseline/comparison.mp4` uses the
archived early AL, exact native replay, recent point baseline and recent all-feature
control, same camera and physical scale,201frames,.3x playback, cloth-only display.
Original hashes/configuration/measurements in that folder. The .5mm event count
is descriptive, not a proposed acceptance threshold.

### Page-to-page identity correction (2026-11-03)
User asks why tessellation-videos.html differs from the recent "new scheme" results.
Verified all trajectory SHA256s against both video manifests: unchanged.
The pages use DIFFERENT implementations, not repeated runs of one scheme.
`run_area_budget_scenarios.py:29` uses FrankaStaticQuadrature on existing native
rows/histories with area budget grouped by vertex/body/side. Flat variants alter
only the lower top-face triangulation: original137vertices, flip137, refined138.
`feature_addback.py:77,85` clears mixed native responses/removes their numeric
publication except selected add-backs; `StaticQuadrature` supplies independent
point samples and histories. Its budget uses vertex/body (no side partition),
always reserves one point contribution, then deducts feature area. Its line94
subdivides every face on both boxes, yielding161vertices. Native BSR assembly
is replaced with the diagnostic point-response publisher. This is a hybrid
add-back experiment, not the full native weighting scheme from tessellation.
Both use200frames,dt10ms,5x10,RF,LSoff; similar budget does not make them equivalent.
Original weighting flat late ranges .0054529/.0229524/.0118194mm vs hybrid
point+all .2479115mm. No inference of AOT failure or run nondeterminism from these
non-equivalent cases. The assistant's "same new scheme" comparison was incorrect;
keep the native weighted path as the current-scheme reference.

### Experimental-code inventory and controlled entry points (2026-11-03)
User requests reliable experimental code and controlled conditions.
- [x] Inventory all95Python files (94 existing + provenance helper) in native-force-recovery; distinguish current numerical chain, presentation, historical/diagnostic and unreviewed files.
- [x] Require new output directories for current mesh/Franka runners; save actual models, algorithm flags, source and native-artifact hashes.
- [x] Re-run the current VT/EE weighted mesh suite in isolated outputs; compare archived sources/trajectories without replacing them.
- [x] Mark add-back results as non-equivalent; prevent accidental current-scheme use of known-invalid runners.
Scope is experiment controls, not a numerical-method change or production acceptance.

### Updated goal: discretization, penalty history and overshoot (2026-11-03)
User explicitly sets baseline to original native contact handling, without experimental area weights or point substitution. First pass sandwich scenarios; only then run Franka validation. Earlier controlled Franka run preceded this instruction and is not acceptance evidence.
- [ ] Quantify local assembled contact stiffness from contact discretization, and connect observed excess stiffness to overshoot by controlled intervention.
- [ ] Quantify interaction with per-row force/penalty history, including geometry/weight changes and penalty growth after zero recovered force.
- [ ] Proposed method passes every sandwich scenario with no visually apparent vibration comparable to point-only reference; preserve required VT/EE coverage.
- [ ] After sandwich passes, full Franka double fold succeeds.
Baseline means Simulation with original contact processing, no FrankaStaticQuadrature adapter. Existing weighted results are a separate experimental arm, never the baseline. Pin model, initial state, dt,5x10,RF,LS,DAT,source/native hashes. Diagnostic captures must not mutate state. A coefficient comparison alone does not establish the cause of motion.

#### Native baseline capture evidence (2026-11-03)
`native_stiffness_history.py` changes only scheduling of read-only captures. Baseline has no weighting/sampling adapter. Curved original and split each captured1000outers; v3 split additionally saves full contact data. First failed capture read shared counters after DAT; fixed by capturing immediately after dual calls and before DAT; failed v1 is excluded.
v3 split peak local stiffness 71167.316440N/m at frame19/outer3; fixed-active initial-penalty diagonal 71158.022217N/m; multiplicity 44.473764. Per-row initial1600N/m. Full metrics in stiffness-history/summary.json.
Frozen evaluations reproduce native force within2e-3N and native tangent within2e-3N/m on its selected branch. Some FP64/offline and FP32/native active decisions differ near zero force; record these explicitly and retain actual native F/H as the baseline, never replace it with offline classification. Penalty-history reset and multiplier reset are offline counterfactuals, not adopted changes.
History transport decomposition uses exact contact keys and old/new barycentric weights: delta nodal multiplier = interpolation term + warmstart transport/reset term + birth/death term; residual below1e-10N. Largest sampled change1.570N, transport/reset1.172N, interpolation.0104N, birth/death.4211N (vector norms not additive). No causal overshoot claim or visual acceptance yet.

#### Stiffness/history cross intervention (2026-11-03)
Fixed saved curved-split model, original-native baseline, dt10ms,5x10,RFon,LSoff,DAT2,6D. `run_contact_budget_pair.py` runs each arm twice with pinned source/native/model hashes. All-row uniform area normalization retains all native VT/EE and history; it did not pass: native late range .494765mm both repetitions, uniform .926223/.886596mm. Diagnostic zero-multiplier alone .625751mm both; uniform+zero-multiplier .395665/.267116mm. The zero-multiplier control removes friction memory and is not a candidate fix. Results in stiffness-history/history-cross-curved-split. Local stiffness budgeting alone and history removal alone are not sufficient explanations/solutions. GPU weighted runs are not bitwise deterministic; native and zero-history arms in this matrix repeat exactly. No Franka run after the sandwich-first instruction.
Next read-only hypothesis: redundant row histories may contain forces cancelling under the current interpolation but not after normal/interpolation transport. Test the nullspace component on identical saved inputs before adding a history-transfer algorithm. Force-preserving projection must also be checked against the friction cone; unconstrained pressure averaging cannot silently become a proposed fix.

#### History identity correction (2026-11-03)
The earlier algebraic transport decomposition matches by canonical contact key. Its `normal_transport_N` label is too strong: native persistent contacts can change canonical keys; the history arriving at the same key may originate in a different prior slot/carrier. A direct warmstart-law reproduction failed despite small force discrepancies; importantly, a matched-by-key penalty decreased within an outer (1600.009 ->1600.0007), impossible under same-source warmstart, exposing the incorrect identity assumption. The algebraic decomposition remains valid as a key-based difference, but it does not separately identify normal transport. Do not use it as evidence of a normal-transport defect. Capture actual slots, geometric support and rekey markers to establish lineage before any nullspace-history intervention. No such intervention has been applied.

#### Feasible same-force history oracle (2026-11-03)
Updated slot+unchanged-carrier tracking reproduces native warmstart on retained sources to ~5e-8N. Freelist slot reuse is explicitly excluded; orientation reversal follows the soft-side sign. Unconstrained least-squares history compression violates friction cones, so it was NOT applied. Dykstra reference did not reach the force-equality tolerance in20000 iterations (1.88e-3N residual) and is also not accepted as evidence of strict equality.
A separate offline Clarabel0.11.1 SOCP (installed only under /tmp/vertex-history-oracle; no runtime or project dependency) minimizes row-force norm subject to identical forces at ALL soft and rigid proxy vertices and the original Coulomb cones. Python interface verified against https://clarabel.org/stable/python/getting_started_py/ . Frame180outer1:858rows, interpolation rank181, solved19iterations; nodal-force residual2.4312e-12N, cone residual3.0911e-13N. The feasible alternative differs from original row history by1.4122N in L2 while producing the same physical nodal loads. Native next-refresh transport produces .374739N difference in nodal history force. This demonstrates sensitivity to historical representation at identical initial physical forces; it does not yet demonstrate a vibration fix or establish magnitude of resulting motion. Output native-curved-split-v4/feasible-history-clarabel-f180-o1.json. Multi-frame verification follows.

### Experimental reliability audit and controlled rerun (2026-11-03)
User requires reliable experimental code and explicitly controlled conditions. Scope of this audit is results/native-force-recovery, not a claim that all production code has been verified. No numerical production change.

95 Python files inventoried (94 pre-existing plus the new evidence helper): 3 guarded experiment entries, 7 experimental dependencies, 33 diagnostic/reference files, 32 presentation files, 17 historical numerical experiments, 2 already-disabled historical entries, 1 evidence utility. Every file parses; parsing is NOT semantic or scenario verification. Historical and diagnostic scripts are not approved current baselines. CSV/JSON and readable inventory: controlled-validation/code-audit/.

Three current entry points now record all local experimental/production Python source hashes and a source archive; verify the actually loaded 707 native kernel artifacts, typed bindings, support runtime and mapped libraries; record actual SolverSettings/substeps/initial-position hash and model checksum; check evidence files again at exit; record failed status instead of claiming completion. The paired runner enforces the same saved model, initial positions and actual solver settings across arms. It additionally saves partial trajectories/error/audit data on failure. Franka motion and configuration files are included in the input checks, but Franka was NOT rerun before sandwich acceptance. These checks establish identity and integrity, not mathematical correctness or source-to-binary equivalence.

| id | severity | finding | evidence | suggested action | done-status | user-action |
| --- | --- | --- | --- | --- | --- | --- |
| EV-01 | high | Different native-weighted and point-history hybrid experiments were described as the same scheme | tessellation vs feature-addback changes response/history and box triangulations; 25 archived trajectory hashes still match video manifests | Withdraw equivalence, label both pages and isolate historical entries | done | |
| EV-02 | high | Run identity omitted actual full solver settings and native artifact contents | Three runner records now include runtime-derived settings, model/initial hashes and verified artifact files; source-change and exception rejection checks | Keep provenance guard on current experiment entry points | done | |
| EV-03 | medium | Saved model arrays and newly built GPU arrays have different export interfaces | First extended rerun failed during output, TypeError in array export; provenance status failed; restored .numpy() for newly built models, kept np.asarray for loaded models | Preserve failed evidence, fix recording only, rerun affected suite | done | |
| EV-04 | high | History redistribution trajectory stopped before completion | frame11/outer4 SOCP cone residual2.2901e-8N failed experiment gate; no full redistributed trajectory | Exclude from full-trajectory conclusions; do not relax its numerical gate as part of this reliability audit | open | |

Verification: native original-contact curved-split repeated200frames twice, all201 position arrays bitwise equal to each other and to history-cross-curved-split/native-1.npz (maximum difference0m). Native-row weighting reran all9scenes:3flat variants plus tilted/curved/edge original/split, each200frames. Model/initial equality checked against previous controlled runs; weighted trajectories still differ numerically on repetition, so no bitwise-reproducibility claim. All final output hashes and run-completion records checked. Algorithm vibration acceptance remains open; no new Franka run.

Outputs: controlled-validation/code-audit-native-final, code-audit-extended-final, code-audit-flat-final; summary and exact test results under code-audit. Archived video source files were not replaced. Both video pages now explicitly state that they use different implementations and meshes.

#### Repeatability finding after condition locking (2026-11-03)
The first guarded weighted matrix completed9/9 cases. Exact rerun with identical source/artifact hashes, actual solver configurations, initial positions and all saved model arrays completed8/9; refined-flat failed the existing assertion `scale==0` equals CPU artificial-feature classification. No numeric threshold or force rule was changed. The experiment is marked failed. Added structured failing-row context to that assertion and partial-trajectory/contact-state saving in the runner; five further diagnostic flat runs did not reproduce the assertion, so its cause remains OPEN. Do not call it a proven physical failure or silently waive it.

Even among completed same-condition pairs, max corresponding CLOTH coordinate differences over the full trajectory are4.09833mm curved-original,5.32306mm curved-split,2.27415mm edge-original,14.57601mm edge-split. These are repeat trajectory differences, not late vibration amplitudes. First differences in these four scenes occur at frame3/4 at3.73e-9,2.31e-9,1.02e-8,5.77e-8m respectively. These facts establish failure of robust repeatability; they do not uniquely identify atomic summation or uninitialized memory as its source. No current weighted-path stability claim is accepted.

Native original-contact baseline remains bitwise identical over201 positions in two fresh runs and the previous stored trajectory. Provenance failure tests pass: intentional exception and modified input both record failed status; historical blocked entries reject direct execution; final output hashes match. `run_contact_budget_pair.py` now requires explicit experiment selection (no silent weighted-method default). The inventory/report and original tessellation page show the repeatability failure prominently. Overall goal and EV-04 remain open.

| id | severity | finding | evidence | suggested action | done-status | user-action |
| --- | --- | --- | --- | --- | --- | --- |
| EV-05 | high | Weighted trajectories diverge despite identical recorded conditions | controlled-validation/code-audit/repeatability.json; actual solver, all model arrays and source/artifact hashes verified | Treat weighted result as unaccepted; localize first divergent response/weight before another acceptance claim | open | |
| EV-06 | medium | Refined-flat repeated run fails zero-weight classification oracle | code-audit-flat-repeat/provenance.json and log; later five diagnostic retries complete | Preserve failure, capture row evidence on next occurrence; distinguish oracle disagreement from physical invalidity | open | |

### Continue stiffness/history goal after provenance audit (2026-11-03)
Previous turn made progress: baseline replay/control enforcement and weighted repeatability failures changed which evidence is admissible. No live job is being assumed. This turn will finish the interrupted force-preserving history intervention using exact cone projection of the reference solver's floating-point output, with ALL existing equality/cone/writeback gates unchanged, and quantify area-times-history changes on frozen native states. Production untouched; no Franka until sandwich passes.

Frozen native-state all-row area audit: match native slot plus unchanged carrier, compute the hypothetical uniform areas at both geometry states, and isolate (a_new-a_old)*lambda_after_transport at the new interpolation. Largest sampled soft nodal L2 change .0803111N at frame200outer3, versus .294928N current weighted historical load; largest individual vertex .0742073N. This is an offline counterfactual on native states, not a measured alternative trajectory or a causal overshoot proof. See stiffness-history/area-history-frozen.json.

Force-preserving offline reference: cone projection allowed unchanged reference gates to proceed to frame65, where full-row-rank forces were uniquely fixed. Full-row-rank identity then exposed another numerical failure with sparse equality solve. Nullspace elimination guarantees the equality algebraically but creates a dense expensive reference; interrupted it explicitly after >50frames rather than use it as a production path or report completion. All failed/partial outputs retained. Continue with the local area/history unit-conversion control, with separate unchanged reevaluation control, to test a concrete inexpensive mechanism.

### Reliability status and completed area/history control (2026-11-03)
User again requires controlled conditions and an honest statement of usable experimental code. Inventory refreshed to96 Python files, including physical_history_budget.py; all parse, with no semantic acceptance inferred. No production numerical edits in this audit.

area-history-curved-split completed all8 arms (4methods x2),200frames each; provenance complete, changed_files empty, all recorded output hashes verified. Its native repetitions match each other and code-audit-native-final/native-1.npz bitwise. Late local relative-height ranges in mm: native .494765/.494765; uniform .944044/.958699; identical response republication .794665/.711205; physical-history conversion .971890/.758656. Audited unchanged-republication F/H error0; physical weighted row-history error at most7.45058e-9N; active numeric membership checks passed. Preserving row physical history under changing weights is NOT sufficient to remove vibration. No success or production adoption claim; all-scenario sandwich and Franka acceptance remain open.

The report explicitly separates guarded execution from algorithm acceptance. Old hybrid add-back is not an equivalent current-method comparison. Weighted repeatability remains unresolved. Native reproducibility is limited to the measured curved-split case, not a blanket correctness claim for production.

### Sparse feasible-history reference continuation (2026-11-03)
Previous goal turn: progress (verified completed area/history controls and corrected evidence inventory), overall acceptance still open. Dense nullspace reference at f180o1 costs2.52seconds per solve even with one CPU thread. Independent nodal equalities with sparse blocks and the same cone-feasible target solve all35 saved native endpoints in0.437seconds total; all full-nodal/cone gates pass. This changes reference conditioning, not runtime formulation or gates. Proceed with guarded full200-frame paired native/history-redistribution trajectories; exclude on any failed force-preservation gate.

Sparse-origin reference completed repetition1 to200frames in20.29seconds; range .570279mm versus native .494765mm. Repetition2 failed at frame53outer2 with full-nodal residual1.50715e-6N (gate1e-6N); failed evidence retained and bad state not written. This is one completed diagnostic trajectory, NOT a completed repeated comparison. It does not support history-representation redistribution as a sufficient vibration cure. Next isolate spatial nodal history interpolation (a changed approximation, not force-preserving) alongside native and uniform budget, without removing VT/EE or adding a damping parameter.

Nodal-history first run stopped on an audit bug: packed integer IDs viewed as floats include NaN bit patterns, so numeric array equality rejects identical storage. Changed the read-only untouched-Inputs/Data assertion to uint32 bitwise equality; simulation kernels unchanged. Added reported moment change required by the experiment contract. Failed run remains excluded.

Nodal-history audit correction: on bent cloth a single barycentric row may span distinct vertex-side groups. Mass-lumped B rows sum to one over the opposing-body domain, not separately over each side. Check the actual conserved opposing-body resultant and separately report side-resultant redistribution; no numerical algorithm or tolerance changed. Earlier side-conservation claim withdrawn.

### Completed control disposition and reliability update (2026-11-03)
No production numerical change; no mechanism accepted. Five completed paired diagnostic runs have complete provenance with unchanged pinned inputs, verified output hashes, identical actual within-run settings/model/initial states, and all native trajectories bitwise identical to code-audit-native-final/native-1.npz (201 arrays). Raw verification: controlled-validation/code-audit/latest-controls.json.

| Control | Late relative-height range, repetition 1 / 2 (mm) | Interpretation |
| --- | --- | --- |
| Native baseline | .494765 / .494765 | Reproducible measured baseline only |
| Nodal history | .653757 / .819761 | Not a fix; post-cone projection alters body resultants, so not force-equivalent |
| Nodal history plus uniform area | .761466 / .330850 | Not robustly quiet |
| Native identical response republication | .494765 / .494765 | Matches native |
| Continuous offset response | .780190 / .780190 | Does not improve; production offset retained |
| Contact interpolation variance matrix addition | .851908 / .693278 | Not a fix; changes finite-budget primal iteration, not original KKT equivalence |
| Same matrix addition plus area | 1.146493 / .473701 | Not robustly quiet |
| Convex normal-cone response filter | .886947 / .886947 | Does not improve by itself |
| Same filter plus area | .539619 / 1.103796 | Does not improve robustly |

The frozen contact Gram audit shows constant-force/area preservation does not preserve interpolation stiffness modes. The frozen convex normal audit at frame180outer1 finds 562 support-condition violations among734 active mixed rows, accounting for .7305123 of the measured contact stiffness trace, not the maximum eigenvalue. Neither observation proves vibration causality: the corresponding interventions above failed to solve it. Convex masking is experimental and not generalized to Franka. No weighted method is accepted.

Sparse SOCP repetition1 completed200frames at .570279mm, but repetition2 failed unchanged full-nodal equality gate at frame53outer2 (1.50715e-6N versus1e-6N). Preserve as partial diagnostic only; EV-04 remains open. EV-05 weighted repeat divergence and EV-06 classification oracle disagreement remain open. Inventory refreshed without claiming syntax checks are semantic tests. All-scene sandwich quietness and Franka full-fold acceptance remain unfinished.

### First-divergence instrumentation (2026-11-03)
Previous goal turn made progress by completing/validating five diagnostic result sets and rejecting their stability claims. Next isolate the unresolved weighted repeat divergence before new algorithm trials. A read-only two-run trace captures native inputs immediately before weighting and groups/totals/scales/F/H after weighting for every outer of the first10frames, with the existing saved model and settings unchanged. Compare slot-sorted live records bitwise; do not infer uninitialized storage from unused fields. This instrumentation synchronizes snapshots, so absence of divergence would not prove uninstrumented determinism.

First-divergence result: after aligning by native pair keys (slot allocation order itself differs), both repetitions are identical through f3o1 pre-weight. At f3o1 post-weight,3 group totals differ by at most9.53674e-7,26 row scales differ by at most1.49012e-8, and155 force/tangent components differ. At f3o2,45 anchor/trial coordinates differ by at most9.31323e-10m. This localizes the first observed arithmetic difference to experimental area accumulation, not changed initial conditions or AOT. It does not yet establish the cause of the physical vibration or rule out subsequent assembly-order effects. Raw traces: stiffness-history/repeat-trace/run1; canonical-differences.json. Proceed with fixed canonical FP32 accumulation only.

### Fixed-order replay and single-perturbation mechanism (2026-11-03)
The canonical FP32 accumulation diagnostic completed200frames twice with all201 positions bitwise identical. Late relative-height range .862222mm in both; no vibration cure. Its first10-frame traces are also identical when matched by pair key. This resolves the first observed divergence mechanism for THIS all-row curved-split experiment, not all older filtered schemes or scenarios. Atomic accumulation order introduces different last bits in weights. Do not reinterpret this as a need for FP64 runtime.

Two additional200-frame trajectories differ only in the measured scale arrays substituted at f3o1 (max1.49012e-8); every subsequent accumulation is fixed-order. All keyed pre-substitution raw/state/data inputs assert identical to the original trace. Maximum complete trajectory difference1.358940mm; late ranges .851219/.618954mm. First activation mismatch f4o3; first key-set mismatch f5o1. First large f4o1 nodal-force difference .0348969N occurs while all667 keys match.

Concrete f4o1 source: EE key[305,629], vertices[5,16,123,128], sin²(angle)≈3.16e-7. Endpoint coordinates differ by at most2.14204e-8m; FP64 exact closest-location parameter changes soft weight .02044897→.15590324, shifting the application location .677342mm. Native FP32 agrees to≈1e-7 in weights. Both row histories are exactly zero. Thus this is true geometric conditioning, not incorrectly computed closest points; forcing FP64 would not remove it. Area denominators also transfer this perturbation to neighboring rows (e.g.[308,629]). Exact frozen decomposition of BᵀaF at f4o1: ΔB term norm .092421336N, Δa term .063986763N, ΔF term7.45377e-5N; vector-sum residual7.10581e-16N. Norms partially cancel and must not be summed as causal percentages. Local force-distribution change dominates the unweighted response change at this endpoint.

Evidence: stiffness-history/repeat-trace/index.html, verification.json; four completed provenance records and all recorded outputs rehashed. FP64 reference only, no runtimeFP64. Trace instrumentation is synchronizing and intentionally CPU-heavy; not a production/performance implementation. Goal remains active; all-scene sandwich and full Franka acceptance remain open.

Literature direction inspected, not adopted: original IPC paper Section6 discusses nondifferentiability/poor convergence at parallel edge-edge distance and uses a mollified edge-edge barrier (https://ipc-sim.github.io/file/IPC-paper-fullRes.pdf; retrieved text, full80MBPDF web fetch failed). A scalar frozen response weight would NOT equal that complete potential's gradient/Hessian; no claim of a full IPC implementation or permission to drop VT/EE. Next numerical design must address closest-location distribution conditioning while preserving physical contact coverage and its force-history meaning.

### Near-parallel response intervention (2026-11-03)
Previous turn made progress: canonical accumulation replay and one-perturbation200-frame trials locate genuine nearest-point ill-conditioning and quantify its force-distribution amplification before large history differences. Continue with an explicitly frozen angular-measure diagnostic, using published IPC angular function but not claiming IPC energy derivatives or equivalence. Require original native baseline and fixed-order area control in the same runner; preserve all detection/DAT. No production edits or Franka run before sandwich acceptance.

### Actual-state comparison controls and current code validity (2026-11-03)
User again requires reliable code and strict condition control after incompatible videos were presented as one scheme. This turn audits recording and existing evidence; no production numerical change and no new proposed solver mechanism. The scoped inventory now includes110 Python files (99root,11nested), excluding archived sources. Three root entries have guarded execution;17historical numerical scripts are not current baseline entries;2known obsolete entries reject direct execution. All110parse, which does NOT certify numerical correctness. Do not extrapolate this scoped audit to the full production repository.

Found a specific remaining recording omission: initial-position hashes alone did not encode actual velocities, gravity, external forces or body state. ExperimentRecord schema2 now hashes initialized vertex position/velocity/force/gravity/contact settings, body pose/velocity/force when attached, and joint state/control/multipliers when attached. It also records actual time, units, cache parameters, graph mode and batching mode. The scenario runner records graph mode after disabling it. Existing older records remain schema1; no missing state has been reconstructed or retroactively certified.

Validation: state-identity-native runs original native curved-split2×200frames, same actual recorded conditions, all201position arrays bitwise equal between repetitions and to code-audit-native-final/native-1.npz. state-identity-negative deliberately changes each of vertex velocity, gravity, body velocity, body force and contact settings: every returned condition fingerprint differs and is rejected by the paired comparison equality; restoring each value recovers the exact baseline fingerprint. This is a condition-check test, not a trajectory. All output hashes rechecked.25archived video-source hashes still match; the disputed tessellation and add-back pages remain incomparable because both algorithm/history and geometry differ. AOT integrity does not prove source-to-binary semantic equivalence.

| id | severity | finding | evidence | suggested action | done-status | user-action |
| --- | --- | --- | --- | --- | --- | --- |
| EV-07 | high | Initial-state evidence omitted actual velocity, gravity and body-state inputs | Schema2 captures initialized state; five intentional mismatches rejected, restored state matches; native2×200replay unchanged | Retain actual-state fingerprints for future controlled experiments; do not upgrade old evidence | done | |

Completed earlier isolated controls verified this turn: parallel-ee/curved-split8arms and inertia-budget/curved-split6arms each have complete provenance, no changed pinned inputs, all output hashes match and native trajectories match the archived baseline. Both repeats agree in each method. Late relative-height ranges(mm): native.494765; fixed-order area.862222; frozen EE angular measure.777180; area+angular.841364; identical native response republication.494765; inertia-derived soft tangent budget2.775947. Neither intervention solves vibration. The inertial inequality bounds the soft-only tangent with fixed rigid displacement, not the full coupled system. Do not adopt either as a production fix.

Read-only native history distribution evidence is retained in stiffness-history/repeat-trace/native-history-distribution.json. At frame50outer2,834same-slot/same-carrier rows yield support-relocation norm.0547584N and history-transport norm.1239054N, combined nodal load change.1543712N (identity error8.89e-16N). These are vector decomposition norms, not additive causal percentages or a proof of energy injection. No new frozen-geometry experiment was run in this turn.

Current verification: controlled-validation/code-audit/state-identity-verification.json; readable inventory/report at controlled-validation/code-audit/index.html. EV-04/EV-06remain open; EV-05 is localized only for the fixed-order all-row curved-split control, not all weighted cases. No contact-weighting fix, all-scenario quietness, or Franka success is claimed. The goal remains active.

### Condition-control follow-up (2026-11-03)

User requires an honest inventory of usable experimental code and enforced comparison conditions. Recheck current inventory, archived video-input hashes and saved native repetitions; do not run a new numerical intervention. Paired runners currently compare recorded conditions with Python `assert`, which disappears under optimized Python. Move that check into the existing evidence recorder with an unconditional exception before stepping; retain actual state/configuration evidence for a rejected arm. This changes experiment validation only, not solver behavior or production code. Historical results are not retroactively certified.

### Coplanar response-normal control (2026-11-03)
Previous goal turn made progress by fixing missing actual-state evidence and validating intentional condition mismatches. This continuation checked earlier frozen-geometry experiments before acting: sandwich-active-set-investigation.md records full frame-local freezing of row IDs, coefficients, normals and offsets; that alone did not cure motion. No duplicate frozen-geometry run was made.

Independent design: contracts/surface-normal-contact-experiment.md. Isolated implementation: results/native-force-recovery/stiffness-history/surface-normal/run.py. On the same curved-split model, replace response normals of eligible coplanar internal rigid features by outward patch normals only when the soft witness projects inside a patch triangle and is outside its plane. Keep native VT/EE IDs, coefficients, detection and DAT; retain world-vector history, penalty and episode. Recompute offset consistently from unchanged prior relative position. Native warmstart already ran, so this is a post-warmstart geometry intervention, NOT an exact alternative transport or unchanged normal-history claim. Original native law, linear recovery and numeric list publication remain. Optional area arm uses fixed-order FP32 sums. No production source or AOT changes.

All8trajectories complete200frames, two per method, same actual recorded model/initial physical state/solver settings. All output hashes checked. Native and identical response republication match prior baseline in all201positions; both repetitions of each intervention are bitwise equal. Late relative-height range / second-difference RMS(mm): native and republication.494765/.065766; surface normal.631918/.070713; area+surface normal.856035/.080599. At surface-normal f180o1,562of844rows meet correction criteria, maximum normal-vector change1.39477. Unchanged row support, keys, force-history vector, penalty, episode and unrelated geometry fields pass bytewise checks; unit normals and active-list membership pass. Projection membership is checked by the implementation's FP32 barycentric criterion; a separate independent geometry oracle was not completed, and this failed improvement control is not geometric acceptance evidence.

This falsifies the sufficiency of this particular response-normal intervention under the fixed budget, not the relevance of normals or all possible geometry treatments. It is NOT a solution, is not promoted, and is not sent to Franka. Verification: stiffness-history/surface-normal/verification.json. Existing full-goal acceptance remains open.

Primary literature rechecked: Convergent IPC, Section4 (https://arxiv.org/html/2307.15908), defines vertex/edge quadrature plus overlap subtraction, rather than independent positive per-row area scaling. Its combined discretization retains both vertex and edge quadrature; the paper also states approximation limitations. This supports investigating an actual consistent discretization, but does not validate our AL-history adapters or establish vibration causality. No CIPC implementation or new continuum-convergence claim was made.

### Condition-control follow-up verification (2026-11-03)
Inventory refreshed to111 experimental Python files, including12nested scripts; parsing is not correctness certification.25archived video-input hashes and14saved native output hashes rechecked unchanged. Saved native2×200trajectories remain bitwise identical across201positions and match the prior archived baseline. No new simulation ran. Four same-input paired runners now invoke the evidence recorder's unconditional mismatch rejection; an optimized-Python CPU unit test accepted identical controls and rejected changes to dt,outer,substeps,time,cachecapacity. This test used synthetic state only; the earlier actual-state negative checks remain separate evidence. No production source/AOT modified, no weighting fix accepted. Current-audit.json and condition-gate-verification.json retain exact scope.

### Area/history continuation (2026-11-03)
Previous goal turn made progress by enforcing condition checks and refreshing the evidence inventory; vibration acceptance remains open. Read-only budget-history-audit examines35saved native snapshots. The proposed far-retained-row denominator explanation must be tested before any intervention. Continue with a separately specified material-node-history experiment: unlike the earlier live-row post-dual averaging, it carries one material field to the next outer, includes zero histories in its mass denominator, and can initialize newly born native rows. This deliberately changes warmstart, not geometry or the solver. Independent contract: material-history-field-experiment.md. No production adoption, no Franka before sandwich acceptance.

### Material-history and area-denominator results (2026-11-03)
Read-only audit: stiffness-history/budget-history-audit/audit.py and summary.json.35native snapshots, offline FP64 sums only. An intermediate commentary incorrectly generalized first-outer results to all outers; corrected immediately after inspecting all35. First outers have zero far-inactive denominator share in loaded soft groups, but later outers do not: f10o3 mean .590357, f10o4 .369645, f180o3 .406088. These are arithmetic means over loaded material groups, not a percentage of total physical force. A far row means current anchor witness distance exceeds the existing detection margin; this is not permission to delete it because trial response may still be active. The counterfactual episode-weighted denominator would increase aggregate soft stiffness on these states, not reduce it; no trajectory implementing that denominator was run. This establishes area allocation depends on retained history membership, not that it is the vibration's sole cause. Offline trace is the soft diagonal trace sum of beta² H, not unweighted row trace.

Material-history experiment completed8trajectories, two each at200frames. All actual initialized-state/model/settings fingerprints agree. Native control and all-row fixed-order area control are bitwise equal to the earlier parallel-ee controls in all201positions. Each method repeats bitwise; all12recorded output hashes match and no pinned input changed. Algebra checks: constant-field reproduction, duplicate split with split area, inclusion of zero histories; active numeric list and unchanged non-force state/geometry pass at recorded outers. The replacement deliberately changes warmstart/force distribution; no exact resultant-preservation or complete geometric-contact claim.

Late relative range / second-difference RMS(mm), both repeats identical:
- Native: .494765 / .065766.
- Area only: .862222 / .077854.
- Material history only: .483027 / .045027.
- Area plus material history: .705557 / .050576.

Final cloth mean z(m): .0132084/.0131855/.0132740/.0132171 respectively; upper body mean z .0214747/.0214414/.0216588/.0215202. These endpoint heights do not independently certify physical contact or lack of locking. The history field changes the high-frequency statistic but does not establish quiet trajectories comparable to the point-only reference. Not promoted; no Franka test. Verification and synchronized four-arm video are under stiffness-history/material-history/. Full goal remains open; no new completion claim or production change.

### Episode-area denominator intervention (2026-11-03)
Previous goal turn made progress: eight matched material-history trajectories completed and ruled out that projection as a sufficient fix; all35snapshot audit established far-inactive budget dilution in later outers. Next isolate just the normalization's effective episode measure. Independent design: contracts/episode-area-budget-experiment.md. Preserve all rows, native lifecycle and budgets. This deliberately changes effective weighting and cancels isolated-row fading; not described as native equivalence. No production edits or new Franka test.

### Episode-area result (2026-11-03)
All6trajectories completed200frames, two each of original native, fixed-order all-row area and episode-denominator area. Actual initial-state/model/settings checks agree. Each arm repeats bitwise in201positions; both controls also match material-history experiment archives bitwise. All10recorded output hashes verified, no pinned input changed. Synthetic partition/duplicate/vanishing-measure checks and recorded effective area budget, response scaling, unchanged state/geometry/numeric list checks passed.

Late relative range / second-difference RMS(mm): native.494765/.065766; area.862222/.077854; episode_area1.010348/.093120, identical repeats. Thus accounting for the existing episode in the area denominator does not cure the motion and is not adopted. This intervention increases effective integrated stiffness relative to the all-row area control on the frozen native states; do not describe it as reducing stiffness or as native-equivalent history preservation. Lifecycle code and stored history were not overwritten by the adapter, but ensuing trajectories/history naturally differ. No new parameter, production source, AOT or Franka run. Evidence: stiffness-history/episode-budget/verification.json and index.html. Full objective remains open.

### Revisit local normal stiffness on the current recovery path (2026-11-03)
Review found that historical native_stiffness.py endpoint controls used nonlinear AL endpoint updates, whereas the successful historical combination included local normal scale plus linear recovery. Current native recovery already changed, but the current curved-split native+local-normal combination has not been covered by those old failures. Frozen late-state substitutions also do not answer a from-initial-state trajectory question. Test the old exact scale100/(jn diag(bulk)^-1 jn) with current native recovery, no area adaptation and no historical host matrix publisher. Use extra native tangent-free and restored assembly, first verify unchanged-response control. Contract: local-normal-recovery-experiment.md. This is diagnostic extra assembly cost, not a production performance proposal.

### Current-code validity review and condition enforcement (2026-11-03)

User request: identify which current experimental code is usable and control comparison conditions. Scope this review to results/native-force-recovery; do not confuse this with a repository-wide correctness certification. No production algorithm, contract, AOT or trajectory change is authorized by this audit.

- [x] Reconcile the per-file inventory with the filesystem:116Python files, all parsed; five previously missing nested files added. Parsing is not numerical validation.
- [x] Recheck the disputed video inputs:25recorded hashes still match. Tessellation/native-row weighting and feature-addback/point-history hybrid still differ in algorithm and geometry. They are not repetitions of the same scheme.
- [x] Recheck saved native control: both200-frame runs (201position arrays) match bitwise and match the archived original-native reference. All14recorded outputs match hashes. No new simulation was run this turn.
- [x] Recheck latest completed/failed experiment outputs: material-history,episode-budget,local-normal-recovery all match their recorded output hashes; do not equate output integrity with successful experiment.
- [x] Expand actual ExperimentRecord.case rejection tests to24deliberate mismatches under Python-O: timestep,substeps,outer,time,units,cachecapacity,slack,batching,graph; position,velocity,force,gravity,contactsettings,bodypose/velocity/force,jointcontrol/state/multiplier;PCGiterations,linesearch,DATpasses;modelcontent. Identical input accepted. SyntheticCPU test only.
- [x] Replace remaining top-level baseline-area,nonfinite-trajectory and pinned-input asserts in the three current root runners with unconditional exceptions. No response, stiffness, history or solver changes.
- [ ] Full sandwich and Franka acceptance remains open; no contact-weighting fix is accepted.

Important new failed control: local-normal-recovery/curved-split/provenance.json records failed, unchanged pinned inputs, and ValueError('unchanged reassembly differs'). Native-1 completed; reassemble-1 completed only2frames before failing during the next step. local_normal never ran. The discrepancy was not captured with detailed matrix/RHS differences by that runner, so its cause is not established and no stiffness conclusion may be drawn. Do not waive this check or reuse the partial trajectory as a completed comparison.

| id | severity | finding | evidence | suggested action | done-status | user-action |
| --- | --- | --- | --- | --- | --- | --- |
| EV-08 | high | Latest local-normal experiment failed its unchanged-response control before testing the intervention | local-normal-recovery/curved-split/provenance.json; partial trajectory has2completedframes | Resolved by clearing numeric counters and rebuilding rigid partials; both200-frame neutral controls now match native bitwise; preserve initial failed evidence | done | |
| EV-09 | medium | Three root experimental runners used asserts for baseline area or nonfinite/output integrity checks, allowing omission under optimized Python | Assertions replaced by unconditional errors; all116experimental files parse; recorder's24negative cases reject under Python-O | Keep validation unconditional; do not upgrade historical evidence | done | |

Readable status page rewritten to remove accumulated stale/contradictory totals and distinguish repeatable baseline, archival scripts, failed controls and unaccepted numerical proposals. Evidence: controlled-validation/code-audit/{index.html,inventory.csv,current-audit.json,current-evidence.json,condition-gate-verification.json,video-source-audit.json}. No claim that all116files are correct, and no AOT source-to-binary semantic-equivalence claim.

### Reassembly control failure diagnosed (2026-11-03)

Previous goal turn made progress: condition-control fixes, evidence audit, and exclusion of the failed local-normal control. Next action is to repair this experiment's neutral schedule, not relax equality or alter production.
A three-frame isolated replay captures failure at f3o1. Matrix864entries differ (max30485.2734375N/m); RHS90entries differ (max9.735952854N); inverse208entries differ. AssemblyAlgo.columns appends incidences through history.numeric_counts, normally zeroed by contact.clear_reset once per outer. Repeated AssemblyAlgo calls without zeroing that counter duplicated contacts. This is an experiment scheduling error, not floating-point noise or proof of a production repeated-assembly bug.
Also, rigid body partials/preconditioner/RHS are built before BSR assembly; zeroing contact.inputs alone does not remove the rigid contact diagonal. The isolated helper now clears only numeric_counts and calls body_transition.initialize before each extra assembly. Geometry, history, detection and multiplier update are not repeated. Retain exact matrix/RHS/inverse gate and add full native-versus-reassembled trajectory equality before any changed-normal arm. These are implementation repairs of the existing experimental contract, not new mathematics.

### Corrected local-normal comparison completed (2026-11-03)

curved-split-v2 completed all6arms:2repeats of native,reassemble,local_normal. Each unchanged-response outer reproduced matrix,RHS,inverse exactly; both200-frame neutral trajectories equal their corresponding native runs bitwise. All3methods repeat bitwise, original-native archive matches, actual recorded initial conditions match, no pinned input changes,149outputhashes reverified. EV-08's neutral-schedule discrepancy is resolved; the initial failed result remains excluded.

Late50-frame relative-height range/second-differenceRMS(mm):native .4947651029/.0657663047; reassemble identical; local_normal3.0891504288/.2291342318. The proposed old local coefficient with current linear recovery is not a vibration fix. It does not justify a Franka run. k_normal spans341.8984–9623.5801N/m on saved snapshots: not uniformly smaller than native penalty. Independent per-row normalization also cannot remove row-multiplicity dependence: duplicating j with unchanged D preserves100/(jD^-1j^T) for each copy while doubling its assembled contribution. Do not generalize this failure to all contact-stiffness changes.

Offline response oracle:70snapshots,49192rows,FP64force maxdifference5.79247e-6N. Two instances of the same marginal row (f10o5,one perrepeat) disagree on activebranch under FP64, yielding a1166.4N/m tangent difference. FP32 fused-coordinate/dot replay reproduces all observed activebranches, including fn=1.0304802e-8N for that row versus observed1.0304803e-8N; same-branch tangent maxdifference .000751636N/m. This is not a relaxed gate or runtime FP64; branch discrepancy is explicitly explained by arithmetic order. Saved compliance-to-k formula relativeerror≤5.95e-8; independent full-Jacobian oracle was not implemented, so do not claim one.

Evidence:stiffness-history/local-normal-recovery/{index.html,verification-v2.json,curved-split-v2/provenance.json,reassembly-audit/difference.json}. No production code,AOT,history,force law or original test configuration changed. All-scene quiet sandwich and full Franka remain open. The next mathematical issue remains accumulated spatial contact operator and its history support; this local coefficient is excluded as a sufficient solution.

### Sliding friction tangent control proposed (2026-11-03)

Previous goal turn made progress: extra-assembly scheduling repaired and verified neutral over both200-frame runs; local-normal coefficient with current recovery rejected by repeated worse motion. The next check is not another penalty coefficient. Read-only frozen native rows show active sliding contacts still contribute episode*k*I tangential curvature despite disk-clipped friction. Replacing only tangential derivative at fixed normal force would remove2–22% of the soft contact trace in saved post-impact outers (weight each row by sum of squared soft interpolation weights). This alone does not identify the cause of motion.

Independent contract: contracts/sliding-contact-tangent-experiment.md. Retain the original native force, normal tangent, history and VT/EE; change only the SPD tangential derivative for sliding rows at the ordinary response boundary. This differs from older FBA radial controls, which changed both force and coefficients and used host matrix publication. No production change.

### Sliding tangent result and direct-solve diagnosis (2026-11-03)

The isolated sliding-tangent intervention failed during frame4 after3completedframes; do not report a200-frame altered result. Original-native and no-op controls each completed200frames and match each other/archive bitwise. No capacity increase or production change. The backend-policy replay and its matrix-instrumented partial trajectory agree bitwise. The original generic-JIT run differs by 2.95974314e-06m in maximum accepted coordinate; both fail at frame4. All recorded output hashes match; no pinned-input changes. The generic tilelang.jit and existing vertex backend policies are not credited as bitwise equivalent. The direct-solve diagnosis uses only the backend-policy instrumented run.

Formula checks:200offline random fixed-normal-force sliding cases give maximum relative central-difference error2.27e-8; exact formula is PSD and annihilates the normal. Captured device rows change only packedH; force, geometry, history and numericmembership are identical. All changed-row branches in first-contact snapshots match the offline formula. FP64-versus-FP32 coefficient differences grow to .0396N/m on a late failed state; they are retained in failure-analysis.json, not silently zeroed. Row-level roundoff can give tiny negative eigenvalues (~-2.77e-4N/m), but the assembled frozen systems remain positive definite with minimum eigenvalue .00708333N/m, so no loss of matrix definiteness was observed.

Read-only frozen direct solves distinguish this new failure from a PCG-accuracy claim. Construct J from the saved actual row coefficients and rigid trial centers. Restore only the original native contact tangent by A_native=A_changed+ΣJᵀ(H_before-H_after)J; RHS, material/inertial matrix, force, pose and state stay fixed. At f3o3 maximum soft trial increment is .065597mm with restored native tangent,2.723792mm with changed tangent and direct solve,2.485443mm with changed tangent andPCG10. At f4o2 the already-failed trajectory gives41.965mm /611.802mm /612.711mm respectively. Direct residuals<2e-12N. These are linear increments, not accepted penetration, and do not describe the entire native trajectory. Instrumentation was neutral for all stored accepted frames.

Conclusion limited to this control: removing the sliding-direction tangential spring while retaining the same force and other workflow produces large steps even with an exact linear solve. It is not a sufficient vibration remedy. This does not refute contact-discretization effects or justify adding a new preconditioner, extra iterations or arbitrary damping. Full sandwich and Franka acceptance remain open. Evidence:stiffness-history/sliding-tangent/{index.html,verification.json,direct-audit.json,failure-analysis.json,algebra.json}. Current scoped experimental inventory117files; failed runs retained as diagnostics, not accepted implementations.

### Independent handoff continuation (2026-11-03)

Read `contact-vibration-handoff.md` in full and checked the native entry, current
response/recovery/history source, contact-storage and dual-state contracts.
Retain the four open acceptance items above, in order: diagnose discretization
and history, fix full VT/EE, pass every sandwich visual case, then full Franka.
No production source/AOT changes, no broad repository inventory, no additional agents.
`controlled-validation/new-agent-native-20261103/` repeats native twice for200frames;
all201positions are bitwise equal to each other and code-audit-native-final.
795 recorded production-source/AOT entries match; all14 new output hashes match;
actual condition fingerprints agree, provenance complete with no changed input.
This establishes the baseline only, not stability acceptance.

The saved native-curved-split-v4 source also matches current production source.
Its saved late rows have k approximately1600–1603N/m while local assembled
contact stiffness is tens of thousands N/m. Per-row growth alone cannot explain
that multiplicity. Existing angular weighting, area partition and material
history failures are acknowledged; do not repeat those variants.
Next read-only diagnostic: test feasibility and joint normal response of the
complete frozen VT/EE halfspace set, distinguishing independent spring
multiplicity from the geometry of the constraint intersection. Experimental
mathematics stays in `contracts/joint-contact-projection-diagnostic.md` and is
not a production definition. No runtime adoption or success claim.

Joint-normal feasibility diagnostic completed on30 nonempty saved states.
With every dynamic body's original six rigid DOFs available, all30 complete
live-row halfspace sets are feasible. With both rigid bodies frozen and only
rows with soft support considered,17/30 are infeasible; maximum minimax
violation0.5324525106579344mm at f200o2, certified by10 nonnegative dual rows,
J^T lambda residual8.78e-17 and primal/dual objective agreement1.1e-16mm.
This means a fixed-rigid soft-only oracle cannot diagnose the complete coupled
step as geometrically inconsistent. No such full-system inconsistency is shown.
Evidence: `stiffness-history/joint-projection-diagnostic/feasibility.json` and
`worst-certificate.npz`. Constraints retain native relaxed offsets; this is a
linearized normal feasibility check, not a collision, friction or visual pass.

On the13 fixed-rigid feasible snapshots, FP64 squared-distance projection obeys
its KKT and duplicate-invariance checks. Copying every row twice changes the
nodal reaction by at most1.59e-7N; native independent normal Gram maximum
eigenvalue reaches40316.78N/m, whereas the reference's active-face projector
has maximum eigenvalue1600N/m. These are different objectives, not matched
finite-penalty methods. The first default-tolerance projection attempt failed
the1e-6N duplicate check at f180o3 (4.16e-6N); tighter offline solver tolerances
resolved it without relaxing the acceptance gate. Source and final results:
`joint-projection-diagnostic/project.py`, `projection.json`.
Some fixed-rigid projections require up to10.65mm displacement. Together with
the17 infeasible snapshots, this rules out directly installing this soft-only
projection as a contact fix. Friction, dynamic-body metric, history evolution
and a budget-compatible FP32 implementation remain undefined; no runtime
projection experiment or production change has been made.

### 2026-11-04: initial-guess provenance of earliest quiet cross experiment
User asks whether the earliest local-scale + linear-recovery result used the wrong initial guess. Read archived native_stiffness.py and cross-al-linear.json: the runner uses default Simulation initialization, does not explicitly select an initial guess, and records trial/anchor only after finish_outer. Its summary has no frame-entry trial/target witness or AOT fingerprint. Historical chronology places it before target-initial correction, and the earlier task record explicitly labels historical sandwich results as preceding that correction; this is a serious uncontrolled condition, not direct proof of the exact cross binary's initial state. Separate initial-ablation.json directly proves the then-lagging Franka endpoint run had trial==anchor and trial-target difference0.0006812501m, while corrected target arms had trial==target. Do not transfer that Franka witness into proof for cross-al-linear. The quiet cross result cannot be presented as established under the current target initial guess. A matched initial-guess comparison would be required to attribute its stability to initialization or exclude that confound. No simulation or production change this audit. Read-only extracted source and initial-ablation.json live in the external archive/reference-linear-delassus directory.

### 2026-11-04: user reports supplied historical script does not reproduce
User reports another runner executed the supplied historical script and could not reproduce the quiet result. Rechecked current handoff and reference-file-fp32-20261104-001/metrics.json: the current flat-scene reference-file runs already record late ranges 0.41443789146902027 and 1.9411530176346952 mm, versus archived 0.0148426341 and 0.0040251454 mm. The previous chat answer describing only the curved-scene local-normal retest omitted these newer flat-scene reference-file runs and must not be used as the explanation for this failure. The reference-file run uses current target initialization/current AOT and an explicit FP32 inverse adapter; it does not establish the historical executable environment. Historical saved quiet trajectories are not proof that the supplied script reproducibly produces them. Withdraw any reproducible-success claim for this package until provenance and rerun agree. Cause remains open; no new simulation or production edit in this audit.

### 2026-11-04: verify whether actual FBA starts from current positions or target
User requests either reproduction of old quiet result or confirmation of FBA initial-guess behavior. Chose the factual FBA audit; no new solver or production change.
- [x] Inspect actual historical FBA fork and archived test adapters for initialization overrides.
- [x] Numerically compare archived first-outer input for every frame to both current positions and reconstructed inertial target.
Clean /tmp/newton-pranalabs-fba at 0d6bb6faa7c4a8820176bccad7c26b665ca6b553: solver_fba.py:2115–2140 computes inertia and copies _x_inertia to _x_cur. kernels.py:119–151 defines x+dt*v+dt^2*(f/m+g); :211 defines output velocity by position difference. The archived fba_curl.py records `before` before the local/material stage, with dt=.01, five outers, zero initial velocity, no applied particle force and gravity (0,0,-9.81). Both original PD and corrected-stage non-PD adapters leave frame initialization unchanged.
Read archived fba-curl-pd-stages.npz and fba-curl-nonpd-correct-stage-physical-bending.npz, all 200 frames each, 121 vertices: maximum component difference of first-outer `before` and inertial target is 1.862645149230957e-9 m for both; maximum difference from current positions is .0049049993976950645 m (PD) and .00490499846637249 m (non-PD). First-frame z displacement is -.0009809993207454681 m, consistent with dt^2*g and incompatible with current-position initialization. These are raw historical state witnesses, not only code inference; FP32 host reconstruction need not be bitwise equal to GPU arithmetic.
Therefore the hypothesis that these two stable actual-FBA trajectories instead used current-position initial guesses is ruled out. This does not reproduce or validate the separate host AL/linear/diagonal experiment. FBA subsequently performs the material/free bulk solve (solver_fba.py:2721) before contact correction; that later solve must not be confused with frame initialization or inferred as the sole stability cause. Evidence with input hashes and per-frame errors: results/contact-checks/fba-initial-audit-20261104-001/audit.json. No archived script executed, no simulation run, old quiet AL reproduction remains open.

### 2026-11-04: scope correction — historical primal PCG no-bulk branch
User correctly points out prior primal PCG experiment already removed both initial bulk solve and bulk inverse. Re-read archived results/primal-no-bulk/run.py and native/repeat.json: each 200-frame run records 1000 PCG calls and zero bulk_factor/bulk_solve/CR calls; forbidden-operation guards were installed. FB evaluated at current trial, scaling used diag(J diag(B)^-1 J.T), and no final bulk recovery was performed. This is the Vertex Simulation experimental branch, not actual SolverFBA.step. Consequently the preceding actual-FBA target-initialization audit does NOT establish the frame initialization of this no-bulk branch: its runner uses default Simulation and stores trial only after finish_outer. 'Current trial' denotes the FB evaluation point, not proof that frame initialization equals committed/current positions. Historical quiet no-bulk data remain an important counterexample to any claim that bulk solve is necessary; their current-target reproducibility/initialization provenance remain unverified. Do not discard this branch or reuse the actual-FBA audit as a substitute for its audit. No new simulation or production modification.

### 2026-11-04: paired initialization reproduction of no-bulk primal PCG
Active user goal: reproduce low vibration. Previous turn found surviving core,
runner and helper but did not execute the promised comparison. Proceed with
isolated contract contact-no-bulk-initial-reproduction.md.
- [ ] Execute two target/current pairs with exact archived runner/helper and explicit FP32 block inverse.
- [ ] Verify actual frame initial states, unchanged target, no bulk calls and repeated trajectories.
- [ ] Compare complete motion and historical low-vibration trajectory; do not mark success on audit alone.

Paired no-bulk result completed (2026-11-04): all four 200-frame runs finished,
1000 PCG each, zero bulk factor/solve/CR, 123000 explicit FP32 block inverses.
Exact archived runner and NativePCG helper were executed; current coupled_contact
core and current AOT were recorded, no production source/AOT changes. Target
arm's actual pre-DAT soft initial versus inertia maximum error <=1.78e-15m.
Current-position arm installed surface anchor and committed rigid trial only;
inertia bytes unchanged across initial DAT. Witnesses save every frame before
and after initial DAT and at first assembled outer.

| initial | repeat | late relative-height range mm | second-difference RMS mm |
| --- | ---: | ---: | ---: |
| target | 1 | .00001711786 | .000000689043 |
| target | 2 | .00001607109 | .000000633397 |
| current | 1 | .002649628 | .0001089393 |
| current | 2 | .002658202 | .0000958725 |
| archived no-bulk | 1 | .002764196 | .0000832786 |
| archived no-bulk | 2 | .003204188 | .0001198594 |

Thus low vibration IS reproduced for this no-bulk experimental branch under
verified target initialization. A current-position initial guess is not required.
This does not reproduce the separate native AL/linear-recovery+diagonal arm or
isolate which remaining contact formulation/lifecycle detail causes stability.
The historical no-bulk initialization itself remains unproven; similarity to the
current-position diagnostic is not proof of historical provenance.

Target repeats are not bitwise equal (max whole-trajectory q difference4.2282um);
current repeats differ by at most7.1703um. Both target runs are quieter than the
archived low-vibration trajectories, not exact historical trajectory reproduction.
All start from byte-identical saved initial positions. Target cloth mean height
19.5→10.997265/10.997264mm, upper box center80→18.995816/18.995861mm.
Max edge/rest1.00005495/1.00005141; zero reversed triangles and zero triangle-box
intersections at all201 saved frames. Lower geometric gap minimum.492369/.493549mm
with nominal contact radius.5mm; not an exact complementarity/CCD certificate.
Full three-way video shows actual-scale old/target/current at matching frames;
201 frames,1500x520,30fps, full ffmpeg decode passed; frames11/170 visually checked.

Offline review initially subtracted cloth mean in-place from a view of its local
FP64 q copy, corrupting later absolute-height/gap checks (not saved simulation or
video data). Fixed to a copied z array and regenerated all review metrics/video;
only corrected motion-audit.json is used. All raw experiment output hashes and
unchanged input hashes verified. Existing metrics accepted:false denotes no
production acceptance, not failure to reproduce quietness.
- [x] Execute two target/current pairs with exact archived runner/helper and explicit FP32 block inverse.
- [x] Verify actual frame initial states, unchanged target, no bulk calls and repeated low-vibration behavior (not bitwise identity).
- [x] Compare complete motion and historical low-vibration trajectory with synchronized visualization.
Evidence: results/contact-checks/no-bulk-initial-20261104-001/{provenance.json,metrics.json,motion-audit.json,index.html,comparison.mp4}; reproduction runner tests/contact/run_no_bulk_initial_reproduction.py; review tests/contact/review_no_bulk_initial.py. Only the FB/no-bulk target branch has repeated low vibration. The user's combined reproduction objective, including native Vertex AL, remains open.

### 2026-11-04: user requires Vertex AL reproduction, not only FB branch
User explicitly adds original Vertex AL to reproduction scope. Executed exact
archived native_stiffness.py + publisher under current AOT, FP32 block inverse,
normal/al/linear/native bookkeeping, fixed flat scene5x10. Baseline/shadow q,
trial and anchor are bitwise identical. Target/current pairs each200frames,
1000PCG, zero FB/bulk solves, unchanged native history and DAT.

| AL initial | repeat | late relative-height range mm | second-difference RMS mm |
| --- | ---: | ---: | ---: |
| target | 1 | 2.670678125 | .085595502 |
| target | 2 | .301315711 | .029646855 |
| current | 1 | .007211246 | .000084422 |
| current | 2 | .000234524 | .000000888 |
| archived AL linear+diagonal | 1 | .014842634 | .000424097 |
| archived AL linear+diagonal | 2 | .004025145 | .000050119 |

The current-position arms are rejected NEGATIVE controls, not successful
Vertex AL reproduction. Target initialization did not reproduce low vibration. Same scripts/AOT,
only the initial surface trial intervention changed between arms. Body trial in
these current6D runs already equals committed poses: the body copy in the
current-position arm is a verified no-op. The changed variable is cloth initial
trial, while inertial target is untouched. This is a controlled demonstration
of initial-guess sensitivity; it does not prove which binary/initial was used
for the old archived success. Target repeats show substantial variation
(max whole-trajectory q difference3.594mm); current repeats difference.371mm.
Low late motion repeats despite non-bitwise trajectories; do not claim exact
trajectory reproduction or numerical determinism.
Whole-trajectory checks: no saved-frame triangle/box intersections or reversed
cloth triangles in any of four arms. Current max edge/rest1.02543/1.01342,
consistent in magnitude with archived1.03326/1.01354; both upper boxes fall to
18.99993/18.99995mm. Surface gap minima .02443/.14206mm vs nominal .5mm contact
radius: no claim exact complementarity or uninterrupted CCD certification.
Fresh video includes archived AL/current target/current-position at actual scale;
201frames, decoded and inspected frame170. Evidence al-initial-20261104-001.
The target-initial production AL stability issue remains open; no production
initialization switch or acceptance was made.

### 2026-11-04: contact-discretization hypothesis, paired row-refresh intervention
User suggests FBA's contact discretization may explain remaining differences.
Both fresh FB/no-bulk and AL use Vertex detection, but solver row lifecycles differ:
FB retains first-admitted support/normal/J within a step; AL consumes refreshed
native rows. Isolate only retained vs live-row refresh in the quiet FB branch,
keeping target, formula, row scale, friction, PCG10/RF, native history/DAT fixed.
Run retained and live twice, contract contact-no-bulk-row-refresh.md. Live rows
rebuild geometry from current native keys, transport old internal tangential
multipliers into the new frame, keep normal lambda and omega, new rows zero.
No claim that this isolates normal/support/retirement separately.
Completed retained/live/live-repeat: late relative-height ranges respectively
0.0000257922 / 0.000877899 / 0.0000616597 mm. Each ran 200 frames,
1000 PCG calls and zero bulk solves/CR calls. Both refreshed-row runs remain
quiet with verified target initialization. Retaining geometry within a timestep
is therefore not necessary for quietness in this scene; this does not exclude
other contact-discretization or force-update differences. Evidence:
results/contact-checks/no-bulk-row-refresh-20261104-001/metrics.json and
motion-audit.json. Native Vertex AL reproduction remains unresolved.

### 2026-11-04: user rejects current-position initialization as success
User: do not use current-position initial; it is a NEGATIVE control suggesting
historical tests may have been invalid and no actual key mechanism identified.
This overrides any earlier wording above describing current-position quiet AL
as successful reproduction. AL current-position rows are negative controls only;
not an accepted reproduction, repair, production option or completion evidence.
All further simulations must use verified inertial-target initialization.
Current goal remains OPEN: FB/no-bulk target quietness repeated, Vertex AL target
quietness NOT reproduced. Historical initial provenance is unresolved, so do not
claim definitively that all old experiments were wrong. No more current-position
runs. Preserve negative evidence with explicit labels, not as a successful branch.

### 2026-11-04: target-only native physical-history initialization diagnostic

Continue the live-row FB/no-bulk experiment with the sole additional intervention
of seeding each outer's internal multipliers from native physical contact history
instead of carrying FB's internal lambda/omega representation. This matches the
archived lifecycle history mode; it is not an algebraically equivalent change of
coordinates. Control uses the already verified live-row path. Target initial,
5x10, FP32, complete detection, material, DAT and native history are unchanged.
No production source or AOT changes. Run:
tests/contact/run_no_bulk_row_refresh.py --native-history --output
results/contact-checks/no-bulk-native-history-20261104-001. Complete:
live carried-multiplier control range/RMS .0000374684/.000000992454 mm;
native-physical-history repeats .0812213/.00438607 and .0257120/.00166422 mm.
All 200 frames, 1000 PCG, zero bulk/CR, target initial checked every frame.
This reproduces deterioration from reinitializing internal FB lambda with
native physical force; it does not prove native history itself is wrong.
The two variables differ by omega, so the intervention changes the nonlinear
iterate. Follow-up history-births compares every-outer physical initialization
against birth-only initialization (survivors retain internal lambda), with the
same live rows and settings. No current-position runs or production changes.
Follow-up output: no-bulk-history-births-20261104-001; complete. Every-outer
control range/RMS .0489494/.00268920 mm; birth-only repeats
.00488934/.000259536 and .00793582/.000413288 mm. Both birth-only runs improve
over every-outer initialization but do not match the almost motionless
zero-on-birth/carried-internal control. Thus both new-row seeding and survivor
reinitialization can affect this finite-budget FB experiment. This is not a
claim that native AL should discard its force history.

Next exact archived-script comparison: keep target, native AL normal response
with local diagonal stiffness, linear projected recovery and original BSR PCG;
replace only AL tangent assembly by the archived radial tangent option. Run
native baseline/shadow, AL control, radial and radial repeat under the existing
diagonal reproduction contract. The old current-position option was removed
from this entry; the old no-bulk initial-pair entry is retired from execution.
Output al-tangent-target-20261104-001; complete. Native baseline/shadow q,
trial and anchor match bitwise. AL tangent control range/RMS .428137/.0194444 mm;
radial tangent repeats .873058/.0467816 and .419585/.0344093 mm. Every run has
200 frames and 1000 PCG calls; normal/radial arms have 123000 explicit FP32
block inverses and no bulk solve. Radial coefficient calls exactly 1000 per run.
Target initial checked every frame (maximum error 7.28e-12 m); no current-position
initial intervention exists in this runner. All input and output hashes verify.
Replacing only tangent response does NOT recover the old quiet AL result. The
normal law, physical-force projection and PCG publication differences between
the successful FB path and this AL path remain to isolate. Do not infer normal
FB necessity from this negative tangent-only result. No production changes.

### 2026-11-04: target-only normal-response isolation

Run al-continuous-gap-target-20261104-001: original AL tangent/history/BSR,
local diagonal normal stiffness and linear recovery, replacing only conditional
effective depth with depth-offset on both sides. Original script/control kept
byte-identical; separate staged script has exactly one expression replacement.
Scalar branch checks pass. All target/5x10/FP32; native baseline/shadow gate.
This tests the existing offset's application, not deletion of offset. Complete:
native baseline/shadow bitwise equal; AL control range/RMS4.54459/.116507 mm,
continuous repeats4.19356/.123721 and
2.02995/.0901521 mm. Both fail to recover quietness, with target initial errors
at most1.46e-11m. No default change follows; conditional offset alone is not
sufficient to explain/fix the target-initial reproduction failure.

Code-derived remaining hypothesis: FB normal effective curvature is omega²/D,
not universally 100/s. At g/(s*F)=-1 it is about 8.96/s, whereas at zero it is
100/s. A verified-target min-map comparison is needed before reusing the old
claim that normal FB vs min-map makes no difference. This is a frozen-law
observation, not evidence that stiffness is already the cause of trajectory
instability. No parameter tuning is authorized or introduced.

Physical-force admissibility must also be rechecked under verified target:
no-bulk-physical-clip-target-20261104-001 runs live carried-internal FB control
and two physical Coulomb projections with internal re-encoding. Only the force
projection policy changes after the same single PCG; no new displacement solve.
Record before/after force violations on all1000outers. Complete. This reproduces
the archived physical-clip policy, not a change to production history or initial.
Unprojected control range/RMS .0000352902/.00000140178 mm, with maximum
negative normal force .0294175N. Projected repeats retain low motion:
range .000135704/.0000684484 mm, RMS .00000257386/.00000119062 mm;
after-projection negative normal exactly zero and friction excess at most
7.28e-12N. This proves quietness survives physical-force clipping/re-encoding,
not exact equilibrium of the unchanged preprojection primal step. No extra
primal recovery solve was used. All200frames/1000PCG and FP32 counts pass.

Fresh min-map comparison now runs under verified target with physical projection
in BOTH FB and min-map arms. Only archived normal_minmap coefficient helper
differs; tangent law, local scale/regularizer, live row handling and PCG unchanged.
Archived derivative/tangent/active-AL-Schur checks pass. Output
no-bulk-minmap-target-20261104-001; complete. Projected FB control range/RMS
.000153530/.00000310527 mm; min-map repeats .431308/.0389708 and
.394535/.0384021 mm. All target,200frames,1000PCG,0bulk/CR; postprojection
normal force nonnegative, friction excess <=9.32e-10N. This contradicts applying
the historical "FB and min-map are equally quiet" claim to this verified-target
workflow. Only normal NCP coefficients changed in this experiment. It does not
prove all original AL instability is fixed merely by changing that block.

Reverse test al-fb-normal-target-20261104-001 now keeps native AL tangent,
conditional effective gap, episode, native force history and original BSR PCG,
while replacing only the normal scalar force/curvature block with existing FB
coefficients. Native baseline/shadow and unchanged AL control precede two
target-only repeats. Projection still uses linear recovery; no separate internal
FB state or extra solve. Staged single-insertion adapter audits unchanged
tangential components; zero damping is required. Complete: native/shadow bitwise
equal. AL control range/RMS4.11458/.134736 mm; FB-normal repeats
.0204201/.000828491 and .186034/.00489375 mm. Both improve but vary and do not
match the almost motionless full FB branch. Native tangent/world component
audits pass (first run max tangent force leakage1.39e-6N, tangent curvature
leakage6.10e-5, within FP32 rounding); no damping, bulk solve or extra PCG.
All actual frame initials match target within5.69e-14m for FB-normal repeats.
This is positive reverse evidence for the normal response block, not complete
reproduction of the old AL algorithm or an accepted production repair.

Follow-up al-fb-continuous-target-20261104-001 fixes this normal-FB block and
compares native conditional versus continuous depth-offset gap, retaining AL
tangent/history/BSR and target. Native baseline/shadow precede one conditional
control and two continuous repeats. Sources differ only at the inserted gap
expression. Complete. Conditional control range/RMS .0272202/.00101926 mm;
continuous repeats .0258118/.00102870 and .0399416/.00199508 mm. No further
ultra-low-motion recovery follows from this change. All200frames/1000PCG,
zero bulk solves, source/target/FP32 invariants pass. This tests interaction,
not a gap-only change from AL. The target check is for the soft trial; 6D body
initialization remains the unchanged baseline and is not asserted to equal its
inertial target.

### 2026-11-04: installed PCG interface reproduction

The projected FB/live-row/carried-internal target branch is quiet, but its
historical no-bulk helper packs a dense diagnostic BSR. Run the exact archived
installed-layout publisher with the actual solver.pcg.solve, keeping FB response,
physical projection, live geometry and internal history unchanged. Compare
packed control and two native repeats; audit matrix publication, exactly1000
original PCG calls, FP32 block inverses and target each frame. Native RF/reset
comes from the unchanged solver schedule. No new preconditioner or bulk solve.
Output fb-native-layout-target-20261104-001; complete. Packed control late
relative-height range .0000618213 mm; installed BSR-PCG repeats .0004372521 and
.0002095476 mm. RMS .00000123415/.0000195949/.00000144969 mm. Each native arm
actually called installed PCG1000 times, zero bulk solve/CR, FP32 local inverse.
Maximum relative matrix publication error9.30e-8. Repeated q difference1.49um.
All frame soft trial/target checks pass. Raw hashes checked by independent review;
max edge/rest <=1.000201, no saved-frame reversed triangles or triangle/box
intersections. Video decoded/rendered and frame170 inspected. This excludes the
packed matrix interface as necessary for quiet FB on this scene. It does NOT
reproduce native AL, and does not establish the remaining causal difference.

Lifecycle follow-up remains open: CoupledContactSolve.finish_outer bypasses
contact_recovery but native dual kernels consume its output buffers before
force/episode replacement. Mesh penalty growth is evaluated BEFORE those reads;
mesh force and episode are subsequently overwritten. Do not infer that this
changes penalty or causes quietness without a controlled check. Plane consumers
and all surviving outputs still require audit. No production change made.

### 2026-11-04: native finish buffer audit

fb-finish-buffers-target-20261104-001 failed before simulation because the
constructor wrapper shadowed parsed options with its positional tuple; renamed
that wrapper variable and restarted only after terminal exit, into -002. No
physical result from -001. In -002 all arms use projected FB and installed PCG.
Intervention writes the computed physical forces to recovery buffers before
native dual kernels consume them; the usual final history overwrite remains.
No new solve or production change. Control .000364055mm late range; first
published-force repeat .0000473666mm. Final published repeat 0.000110280908mm, all1000 buffer publications and zero nonfinite reads. This excludes
the stale transient read as necessary for quietness on this tested scene, but
does not prove equivalence or justify a production repair.

### 2026-11-04: native normal internal-variable carry

al-fb-internal-normal-target-20261104-001 completed200frames/5x10/FP32,
actual soft target each frame. Native baseline/shadow bitwise equal. Normal-FB
with original AL tangent/conditional gap/native history/BSR PCG control late
range .02123415mm, second-difference RMS .001143685mm; carrying normal internal
variables within each frame gives .04250925/.1831690mm, RMS .002588784/.003317888mm.
No quiet recovery. The intervention carries surviving normal FB keys, births
use original physical-history seed, final projected force is re-encoded using
the same omega. No cross-frame internal carry (checked all200 frame starts).
Native metadata and tangential law untouched. Each changed run1000PCG,
1000FB calls,123000FP32 block inverses,zero bulk solves. Raw source/output hashes
verified. Not a repair and no production adoption. This rules out normal carry
alone as sufficient in the original-tangent reverse experiment; it does not
exclude interaction with the radial tangent law/full internal state.

Next discriminating comparison: retain this native outer/BSR/recovery lifecycle,
compare the FB-normal + native AL tangent with the complete FB/radial response
and matched full internal state. Isolate tangent law/state rather than attributing
the outcome to initial guess, bulk inverse or the PCG packing already tested.
Do not silently call this the original AL or claim old low-motion AL reproduced.

### 2026-11-04: native tangential response isolation

al-fb-radial-target-20261104-001 holds carried normal FB, conditional gap,
episode scaling, native physical tangent seed, native lifecycle/BSR/5x10/FP32
and target initial fixed. Replace only tangent force intercept and curvature by
existing radial coefficients; assert unchanged normal components. Native
baseline/shadow already match. Two radial repeats pending. The staged legacy
summary field tangent_assembly stays 'al' because its old radial branch is NOT
executed; the actual intervention is the separately inserted radial block in
fb_radial.py, recorded in provenance. Do not interpret that legacy field as
the implemented tangent law. Normal FB calls1000, radial adds1000 coefficient
evaluations, still only1000PCG and no bulk solve. No production modification.

Radial comparison complete: carried-normal/native AL tangent control late
range .01937832mm, RMS .00085405mm; radial tangent .01123589/.01025650mm,
RMS .000591759/.000609775mm. Normal-preservation checks pass; raw hashes
verified, native controls bitwise equal. Still not the complete FB branch's
ultra-quiet result. Legacy summary labels are corrected for future staged
copies; immutable existing raw outputs remain accompanied by the explanation
above. Next al-fb-full-state-target-20261104-001 separately tests tangent
internal carry, then zero CONTACT MULTIPLIER births with full carry fixed.
Position initial remains target. No production edits.

### 2026-11-04: native FB full-state reproduction

al-fb-full-state-target-20261104-001 complete with verified TARGET POSITION,
original native outer lifecycle, BSR/PCG10+RF,5outer,FP32,full contact/DAT.
Radial physical-tangent-seed control range .2007757mm (demonstrates variability
of previous .010-.011mm cases). Full within-step normal+tangent internal carry
with native physical force on births: .02972874/.01025393mm. Same full carry,
only ZERO CONTACT MULTIPLIERS on new keys/frame starts: .00008722875/.0001690004mm,
RMS .00000117242/.00000256521mm. Two fresh native-path low-motion repetitions,
no current-position guess, no bulk inverse/solve, no extra PCG. Each1000PCG,
2000 local coefficient evaluations and123000FP32 block inverses. Target error
<=1.11e-16m in zero-seed repeats; native baseline/shadow bitwise equal.
All raw hashes checked; frame starts reset internal carry in all200frames;
normal component preservation checked. This reproduces FB response inside the
original native lifecycle, NOT the archived original AL formula. Birth policy
is a causal intervention in this matched FB setup, not proof it repairs AL.
Original FBA archived scripts explicitly use contact_warmstart=False; source
solver_fba.py:2043 onward zeros contact lambda/omega per step. This is about
contact-variable initialization, not POSITION initialization.

Reverse AL check al-zero-births-target-20261104-001 is now running: original
AL law/linear recovery/local diagonal response; zero only the copied prior force
for new keys, while retaining native buffers, metadata and target positions.
No FB coefficients. Required before attributing original AL failure to seeding.

AL zero-birth reverse check completed: original AL control late range5.368931mm,
RMS .1484311mm; zero prior-force births .4990036/4.118212mm, RMS .03693373/
.12186163mm. Zero FB calls in every arm,1000PCG,123000FP32 block inverses.
Native baseline/shadow bitwise equal, actual target every frame, raw hashes
verified, every frame's first outer seeds all response rows to zero as specified.
This does NOT reproduce historical quiet AL. Seeding alone is not sufficient
for AL; cannot generalize the successful matched FB intervention to AL.
Original AL remains highly variable. No source/AOT production modifications.

Current reproducible positive result: complete FB/radial law, full within-step
internal carry, zero internal births, original Vertex lifecycle/BSR/PCG, verified
target POSITION. This is not the historical claim that unchanged AL+linear+
diagonal suffices. Next useful same-input distinction is the normal response
under this matched full-state native workflow (FB vs min-map), rather than
revisiting current-position initial or bulk-inverse hypotheses.

### 2026-11-04: native matched FB vs min-map

native-minmap-target-20261104-001 completed, fixed full internal carry/zero
contact-variable births, radial tangents, episode, conditional gap, native
BSR/PCG10+RF/5outer, target positions. The only intervention is exact archived
normal_minmap via fb_at_state; derivative/tangent-preservation/active-Schur
checks pass. FB control late relative-height range .00010523945mm, second-
difference RMS .00000116954mm. Min-map repeats .14103831/.15154664mm, RMS
.02085036/.01926853mm. Native baseline/shadow bitwise equal; all200frames,
1000PCG,0bulk solves,123000FP32 block inverses. Raw hashes verified. This
independently reproduces the normal-map causal intervention in native Vertex
lifecycle, not just CoupledContactSolve. No production modification.

Read-only exact coefficient check: for newly active g<0 and internal lambda=0,
FB gives omega=2,c=s,h=0,D=1.05s, hence K=4/(1.05s). Min-map gives omega=1,
c=h=0,D=.01s, hence K=100/s. Both force intercepts are -K*g. Ratio26.25 was
verified against the actual FP32 coefficient functions. At g=0,positive force,
FB approaches K=100/s too. This is a concrete difference in transient normal
response, NOT proof stiffness alone (rather than branch/formula interaction)
is the unique vibration mechanism. Min-map active-branch AL identity does NOT
make their full activation branches identical. Do not revive that old claim.

The robust current positive result remains FB/radial + full within-step
internal carry + zero births in native Vertex under target initialization.
Three fresh positive runs are now .00008723/.00016900/.00010524mm. Original
AL historical low motion still unreplicated, including zero-birth AL control.

Whole-trajectory review for native-minmap complete: FB max edge/rest1.000207;
min-map1.010419/1.033309; no saved-frame triangle-box intersections or flips.
Video fully decoded and frame170 inspected. Coefficient derivation added to
the same report as a derived artifact. The next minimal reverse comparison,
if continued, is native AL tangential response with FB normal and matching
zero contact-variable births; do not repeat the already excluded position
initial, bulk solve, packing or transient finish-buffer comparisons.

### 2026-11-04: target-only constraint and normal-only zero-seed check

User explicitly rejects current-position initial as a solution: it is a negative
control indicating possible historical confounding. Do not count such runs as
reproduction; unknown historical initial remains unknown, not assumed target.

native-normal-zero-target-20261104-001 completed all200frames per case.
Native/shadow match; target errors <=7.28e-12m. Original AL with zero prior-force
births gives4.229715617mm late relative-height range. FB normal/internal-normal
carry with the same zero prior-force births and original AL tangent gives
.011167120/.011247629mm; second-difference RMS .000284366/.000409766mm.
Each experimental trajectory uses1000nativePCG,123000FP32 local block inverses,
0bulk solves. FB variants use1000normal coefficient calls; no radial tangent
substitution. Raw-file hashes verified by review; saved-frame geometry has
0triangle-box intersections/0flips, maxedge/rest<=1.002126 for FB variants.
This is a normal-law experiment within native Vertex with target initial, not
reproduction of the historical AL formula. Whole original-AL reproduction
remains open. Full FB/radial previous target runs remain markedly quieter.
Report: results/contact-checks/native-normal-zero-target-20261104-001/index.html

### 2026-11-04: separate FB stiffness recipe from normal force law

Previous turn completed the normal-only zero-birth target experiment. Historical
normal/al/linear source uses100/s as recorded; no parameter transcription error
found. Next authorized diagnostic holds the normal-zero setup and keeps the FB
candidate K=omega²/D while replacing its intercept/activation with original AL
max(0, old_normal-K*gap). This changes active curvature where AL differs; it is
not an identical-matrix claim. No position-initial change or production adoption.
Contract and allowlist updated before implementation. Result pending.

First normal-stiffness attempt -001 intentionally interrupted after detecting
a test-counter assertion omitted the new al_fb_stiffness variant (which calls
FB to obtain K). No result from that attempt is accepted. Process terminal
confirmed before fixing the counter and restarting in fresh -002.

Completed native-fb-stiffness-target-20261104-002. Full200frames each,
native/shadow bitwise equal, target maxerror<=7.28e-12m, source/AOT/rawhashes
verified,1000nativePCG/1000FBcoefficient evaluations/123000FP32 local inverses,
0bulk solves per experimental arm. FB-normal control late relative-height
range .0101100607mm / second-difference RMS .00037006735mm. Same FB candidate
K with AL normal force gives .0304978587/.0723581607mm, RMS
.00177580793/.00303152426mm. Not bitwise repeated: max q difference82.85um.
No saved-frame triangle-box intersections or flipped triangles; maxedge/rest
<=1.001427 for changed arms. Video decoded completely and frame170 viewed.

For identical per-outer FB coefficient inputs, replacing intercept/activation
changes up to10.671N normal force; branch differences10679/239529 and9811/239864
row evaluations in the repeats. This confirms that borrowing candidate K alone
does not reproduce the control force law, nor its lower measured motion. It
does not prove a unique global cause or quantify a stiffness-only percentage.
Actual FP32 functions satisfy h_n=-dt²*c_n*lambda_n and
f_n=omega_n*dt²*lambda_n*(1-c_n/D_n)-K_n*gap. Thus the normal RHS is not simply
the AL expression previous_physical_force-K*gap. Scalar identities verified
read-only; example states are explicitly illustrative, not measured trajectories.

Historical original-AL low-motion reproduction remains open; no production
adoption and no current-position initial. Evidence page is
results/contact-checks/native-fb-stiffness-target-20261104-002/index.html.

### 2026-11-04: historical AL trajectory prefix identifies rejected control

Read-only comparison of both archived cross-al-linear runs against all four
previously completed paired initial experiments, with all paired output hashes
verified and actual200frame selected-initial witnesses rechecked. Both archive
trajectories match BOTH current-position negative controls exactly, across every
trial/anchor coordinate (cloth and body), for the first TWO outers. Firstframe
all5outer cloth error relative to those controls stays<=1.863e-9m. TARGET
controls differ at outer1 by2.310e-7m cloth, at outer2 by.299140811mm cloth,
and at frame1 end by.068558380mm. All initial q arrays identical. Firstouter
has ZERO total contact rows, so its first discrepancy precedes all contact-law
interventions. The first2outer equality is not merely similar final vibration.

This is strong direct-trajectory evidence that the historical quiet AL result
shares the rejected initialization/workflow confound. Still no direct historical
frame-entry witness exists, so do not certify every historical frame's initial
or claim uniqueness against all possible hidden changes. It invalidates treating
the old result as evidence of target-initial AL stability; current-position
negative cases are NOT a repair and were NOT rerun. Native FB target reproduction
is separate and valid within its documented experimental scope.
Evidence: results/contact-checks/historical-initial-prefix-20261104-001/
{audit.json,index.html}. Original-AL target success remains unproved.

### 2026-11-04: fresh actual upstream FBA reproduction

Previous goal turn completed the archival prefix audit and identified strong
initialization/workflow-confound evidence for historical AL. Keep that negative
finding; do not rerun current initial. Supplement the fresh target-only Vertex
FB positive evidence with an independently fresh actual SolverFBA run under
contracts/fba-target-reproduction.md. No archived launcher, production edits,
parameter search or claim of identical FBA/Vertex formulations. Pending.

Fresh upstream-fba-target-20261104-001 completed two200frame runs. Clean fork
0d6bb6faa7c4a8820176bccad7c26b665ca6b553, actual upstream PD/FBA machinery,
5outer/10NSN iterations/dt.01/one substep/contact warmstartfalse. Actual model
arrays identical across repeats; all source/AOT/output hashes checked. Both
trajectories are BITWISE IDENTICAL to one another AND to archived
results/native-force-recovery/fba-curl-pd-stages.npz for every q/pose/before/free
array (201completed frames,1000before/after-local states). This is exact fresh
historical FBA reproduction, not merely matching a scalar motion metric.
Each of200frame first local-stage inputs equals the actual x_inertia buffer
bitwise; independent FP32 target reconstruction maxerror1.86265e-9m. No current
position override or contact/material algorithm patch. FBA late relative-height
range .0761231207mm, second-difference RMS .0200512172mm, both repeats.

Comparison video uses this new FBA run, prior verified native-Vertex FB zero-
birth run (.00008722875mm), and untouched target-initial native AL baseline
(2.481948377mm). All raw hashes verified before rendering; complete video decoded
and frame170 viewed. This is a reproduction illustration, NOT a one-factor
causal/identical-material comparison: FBA uses its original PD-stage material
and contact discretization/bulk/dual solver; Vertex experimentalFB uses original
Vertex BSR-PCG, full contact/DAT, no bulk solve. Neither is the historical pure
AL/linear/diagonal formula. Saved-frame triangle/box SAT incidences: FBA523,
VertexFB0,nativeAL0. Counts are accumulated triangle/frame/body intersection
incidences, not unique contacts or continuous collision certificates. Thus do
not present low FBA motion as proof of equivalent nonpenetration.

Evidence: upstream-fba-target-20261104-001/{provenance.json,metrics.json,
historical-reproduction.json,comparison-audit.json,index.html,comparison.mp4}.
FBA reproduction and native-Vertex FB target-only low-motion reproduction now
have fresh numerical evidence. Original AL target-only quietness remains
unproved; historical AL reference is confounded as documented by prefixaudit.

### 2026-11-04: standalone Vertex positive reproduction

Previous turn exactly reproduced actual upstream FBA twice including all
archived stage arrays. Now exclude process-history contamination of the native
Vertex FB positive result. Same core/publisher byte hashes as prior fb_zero,
no numerical change, single trajectory per fresh process, two independent
processes/directories. No baseline/warmup simulation precedes the tested path.
Prior native/shadow proof remains attached to the identical source; current
actual-target/config/source/AOT checks retained. Contract and allowlist updated.

Standalone Vertex FB completed in TWO separate fresh processes:
vertex-fb-standalone-20261104-001 and -002. Each process constructs exactly one
Simulation, no baseline/warmup/preceding ablation. Pinned core and publisher
hashes match the previously controlled success source exactly; actual model,
initial physical states, settings, production Python and loaded AOT hashes
match the earlier fb-zero case. Each runs200frames,1000nativeBSRPCG,
2000FBcoefficient calls,123000FP32local block inverses,0bulk solves. Every
frame actual cloth initial equals target within1.12e-16m. All raw hashes pass.

Late relative-height ranges .000057649637/.000226457626mm; second-difference
RMS .000002242218/.000005639167mm. These are fresh low-motion repeats, NOT
bitwise identity: maxcompleteframe q difference5.496666um; maxtrial/anchor
difference21.591783um. Saved-frame triangle/box SAT incidences0both; maxedge/rest
1.000290/1.000251. Prior actual FBA was separately repeated bitwise and remains
a different material/contact/linear solver, not a one-factor comparison.

Review/video/identity evidence: vertex-fb-standalone-20261104-review/.
Fixed rerun command: .venv/bin/python tests/contact/run_al_initial_reproduction.py
--fb-reproduce --output results/contact-checks/vertex-fb-my-repeat-001
Use fresh output; target fixed, current AOT, no position/budget selection.
This confirms native-Vertex FB success does not require earlier simulations
in the same process. It does not rehabilitate the invalid historical AL claim
or constitute production adoption/all-scenario/Franka acceptance.

### 2026-11-04: completion scope and precision audit

Previous turn established standalone fresh-process Vertex FB low motion.
Rechecked every raw output hash for fresh upstream FBA, both standaloneVertexFB
and paired originalAL initial diagnostics. Completion matrix saved at
reproduction-status-20261104/{audit.json,index.html}. FBA and nativeVertexFB
positive reproductions verified; originalAL target-only low motion remains
unreproduced, unique cause unproved, production adoption not performed.
Asked user whether remaining scope specifically requires originalAL rather than
the already reproducedVertexFB; no assumption of acceptance/goal completion.

Precision distinction explicitly verified in unchanged upstream solver_fba.py
lines162–164 and1050–1057: particle positions outputFP32, interior linear solver
and rigid-contact residual/multiplier arraysFP64. Initial model/state dtype
checks in the upstream runner do not establish internal solver precision.
No claim of fullFP32 upstreamFBA should be made; comparative reports now label
this. Vertex standaloneFB retains explicitFP32 blocks and nativeFP32PCG; its
low motion demonstrates FP64 is not necessary for that experimental result,
not equivalent numerical formulations. No new upstream run or conversion.

### 2026-11-04: remove executable reproduction's full-result archive dependency

While user scope question remains pending, preserve the verified positive
reproduction independently of obsolete result cleanup. Copied exactly three
allowlisted source members into tests/contact/fixtures/al-fb-reference.zip,
with a member-hash/origin manifest. No changed formula or runtime state; no
old AOT. Main AL/FB entry reads that fixture with no fallback to the external
3.4GB archive, pins it in provenance, and retains standalone generated-core
SHA checks. Contract/allowlist updated. One fresh standalone run verifies
execution with the packaged input; no numerical intervention or broad suite.

Packaged-source standalone run vertex-fb-packaged-20261104-001 completed200frames
with sole Simulation,1000PCG,0bulk solves. Generated numerical core and publisher
byte-identical to earlier standalone; model/actual initial/settings/production
source/AOT identical.10,931-byte repository fixture is pinned in provenance;
no external historical archive read by the simulation entry. All raw hashes
verify. Actualtargetmaxerror2.22e-16m; late range .00003592134mm, second-difference
RMS .000001150377mm. This verifies executable dependency packaging only, not
a new numerical algorithm or originalAL success. Evidence includes
packaging-verification.json. Fixed command remains unchanged.

### 2026-11-04: scope question pending — goal blocked audit

Same unresolved scope question has persisted across three consecutive goal
turns: initial completion/precision audit (question submitted), packaging turn
(independent work completed), and current revalidation. No human answer has
arrived. All four current fresh reproduction processes are terminal; provenance
complete with no changed inputs. No remaining independent reproduction/package
verification is needed before that scope decision. Do not generate more variants
just to keep working or redefine oldAL success around FB.

Pending decision: does remaining Vertex requirement specifically demand the
original AL formula achieve low motion under target, or does the verified FB
experimental path satisfy the requested reproduction? If original AL must be
retained, continue the open originalAL diagnosis/repair; if FB suffices, perform
the corresponding final completion audit. Existing originalAL target failure
and historical-initial confound are not called solved. Set goal blocked pending
this user scope decision, not because numerical work is impossible or slow.

## 2026-11-04 Full factorial requested after correcting result interpretation

User: all combinations of factors, no wrong AOT or parameters. The minmap and
AL-with-FB-candidate-stiffness results already substantially reduce motion;
previous descriptions equating non-reproduction of old extreme quietness with
failure were incorrect. Do not discard these positives.

- [x] Pin actual AOT/source/config and verify disabled/native equivalence.
- [x] Reproduce/check successful formula corners against existing sources.
- [x] Run full 5×2×2×2×2×2 factorial with repeats and actual target witnesses.
- [x] Report matched contrasts, interactions and variability, with all results.
- [x] Render decisive comparisons and identify minimal supported changes.

Design: docs/contracts/contact-factorial-experiment.md. Production stays unchanged.

Factorial preflight001: native/shadow bitwise equal; AL-candidate-K corner77
0.04490238mm and FB/radial corner127 0.00032690mm, all1000 frozen capture
comparisons pass against prior successful sources. Stopped dispatcher after
these completed checks, before grid: corrected summary tangent label (config
and actual execution already radial), and mapped inactive native-carry flags
to the same disabled native route so they cannot accidentally select host
publication. These are preflight evidence only, not the final factorial.
Final batch uses four independent processes, two repeats per combination;
not a timing benchmark. All source/AOT remains pinned per process.

Full factorial002 is running via run_contact_factorial.py (4 isolated child
processes, two runs per160 fixed configs). Session39821; log
/tmp/vertex-full-factorial-20261104-002.log. Do NOT edit src or tests/contact
while any child ExperimentRecord is active. Each child pins all these files.
Report updater session98425 invokes build/contact-factorial/report.py every
new completed count. Tables are partial until progress.json has finished.
No production source or AOT changed; native/shadow200frames bitwise match.
Positive corners77,127,159 each check1000 frozen captures against the exact
previous successful source; matrix,rhs,f,h errors all EXACTLY ZERO. Evidence
positive-oracles.json. The first two preflight001 checks also passed but that
dispatcher was stopped after complete children to correct a metadata label and
inactive native carry routing before the full grid002.

First-pass observations (not final causal claims): cases9/11/13/15 keep native
AL stiffness+tangent, linear recovery, zero births; normal/tangent carry flags
are unused for their actual f/H. Late ranges .0001136/0/.0051548/0mm, vs native
2.48195mm. These are valid target runs and output nonzero contact forces.
Read-only saved geometry case9: no intersections/flips, edge ratio1.000041;
upper final center17.518mm vs FB corner127 18.9956mm, so report geometric
state/compliance differences as well as quietness. Absolute-z metrics also quiet,
not an artifact of subtracting mean height. NativeK + linear + history runs
vary .856–2.827mm; unused flags must not be assigned causal effects.

Derived read-only scripts under build/contact-factorial: report.py, plot.py,
geometry.py, video.py, watch.py. No scenario launchers there. First-repeat
video comparison-0-9-77.mp4 uses hashes verified against each provenance, all201
frames fully decoded; frame170 inspected. Results are still partial. Must finish
all320 runs, inspect failures, repeat ranges/conditional contrasts, geometry of
finalists, then update report and task checklist. User asked ALL combinations;
do not stop at this first useful observation or substitute it for final results.

Full-factorial mid-run audit: 111 relevant AOT variants source-checked read-only;
104 match directly. Seven material variants reproduce the previously identified
unused `plane.recovered` signature discrepancy. Independently lowering each of
these seven and deleting only that signature operand (no BufferLoad/Store or
buffer-data use in the body) exactly recovers its loaded manifest fingerprint.
Current evidence: full-factorial-target-20261104-002/material-source-equivalence.json.
No artifact rebuilt or changed. The read-only helper's first attempt additionally
reconstructed an already-matching eighth variant and failed its textual hash;
it is not part of the seven mismatches and is covered by the direct AOT verifier.
The final equivalence audit only targets the seven recorded discrepancies.

Important correction to interpretation, not to measurements: nativeK/AL/linear/
zero-birth case9 is quiet but last-outer trial−anchor max is .639202mm over the
last50frames, RMS .505707mm. Its accepted anchor barely moves while trial still
moves. This cannot be recommended as a resolved solution solely because the
height range is near zero. In contrast, the same audit of first-repeat cases77,
127 and136 finds exactly zero final-outer trial−anchor separation;127/77 have
~.035mm separation only in the first outer. Case136 has zero throughout all five
outers in this late window. These are displacement consistency diagnostics, not
KKT residuals or proof of globally correct equilibrium. Preserve both amplitude
and displacement diagnostics in the final table; do not withdraw the previously
verified low-motion positives. Independent raw/config/hash audit currently passes
all completed trajectories and is rerun once at final completion.

A code-level distinction to retain when interpreting this factorial: minmap and
AL100/s have the same active-branch affine force F-(100/s)g, but not the same
activation test. With physical seed F=dt²lambda, the staged minmap helper uses
g<=sF; the AL100/s response uses F-(100/s)g>0, i.e. g<sF/100. Minmap's assembled
force can therefore be negative before final physical projection while its
curvature remains100/s, in a region where AL assembles zero force/curvature.
This follows directly from normal_minmap and primal_contact_coefficients:
w=1,c=0,h=0,D=.01s,t=-g+D F. It is not evidence that minmap is identical to
native AL with only a renamed function, and not a claim that a particular
contact branch causes the trajectory difference. The factorial's normal factor
selects the entire recorded recipe (intercept, curvature, gate); it is not a
fully independent factorization of every scalar in that recipe. No formulas
or production implementation were changed in this audit.

## 2026-11-04 Full factorial completed: target-only, all 320 runs

All 160 six-factor configurations completed twice in independent processes; zero execution/provenance failures. Native/disabled controls are additional to these320. Four concurrent processes were used; this is not a timing benchmark. No production source or AOT was changed. Actual settings: cloth inertial-target initial, native unchanged body initial, full VT/EE/planes,200frames,10ms,5outer×PCG10,RFon,linesearchoff,DAT2,1substep,FP32,zero bulk solves.

Final independent verification:320 trajectories,7104 output hashes,5763 unique pinned input paths, every-frame cloth target witnesses and unchanged body initialization; all pass. Eight positive-corner runs (including the equivalent unused-T-carry corner79) produce8000 frozen comparisons with exact zero matrix/RHS/force/curvature error against the established successful sources.111AOT variants:104 exact source fingerprints plus7 independently proved unused-signature-only differences.

Report: results/contact-checks/full-factorial-target-20261104-002/index.html. Canonical evidence: progress.json,matrix.json,factor-summary.csv,matched-contrasts.json,effective-configurations.json,independent-verification.json,positive-oracles.json,material-source-equivalence.json,selected-geometry.json.

The following ranges pool configurations differing only in an unused carry flag. Every configured case still has exactly two executions. Motion is late relative-height peak-to-peak, including drift; the separation is the maximum final-outer trial−anchor distance in the same last50frames. Neither is a KKT residual.

| Case representative | Recipe | Pooled runs | Height range min–max mm | Worst final-outer trial−anchor mm |
|---|---|---:|---:|---:|
|0|Native baseline|8|2.4819484–2.4819484|0.4457654|
|8|Native AL / linear / history|8|0.85610187–2.8267659|1.9198867|
|9|Native AL / linear / zero|8|0–0.005154755|0.72585446|
|41|AL100/s / AL tangent / linear / zero|8|0.26847677–4.3570227|0.74111334|
|64|AL with FB candidate K / native endpoint / history|4|8.1141766–11.400074|3.3444196|
|73|AL with FB candidate K / linear / zero / no carry|4|0.03903634–0.17088813|0|
|76|AL with FB candidate K / linear / history / N carry|4|0.030315004–0.16859527|0|
|77|AL with FB candidate K / linear / zero / N carry|4|0.016875588–0.077486654|0|
|104|FB normal / AL tangent / linear / history / no carry|4|0.023385256–0.063120657|0|
|105|FB normal / AL tangent / linear / zero / no carry|4|0.0041010905–0.0099509046|0|
|121|FB normal / radial tangent / linear / zero / no carry|2|0.00029997823–0.00032978055|0|
|127|FB normal / radial tangent / linear / zero / N+T carry|2|6.6439475e-05–7.3305093e-05|0|
|136|Minmap / AL tangent / linear / history / no carry|4|0.010624151–3.1141546|0|
|152|Minmap / radial tangent / linear / history / no carry|2|0.0094403089–0.034465362|0|
|158|Minmap / radial tangent / linear / history / N+T carry|2|0.011359996–0.012650578|0|
|159|Minmap / radial tangent / linear / zero / N+T carry|2|0.1460549–0.18890957|0|

Conclusions supported by these runs:
- The AL force formula with FB-derived candidate stiffness plus linear recovery can reproduce low motion using original AL friction and originalPCG. For corner77 the two exact runs are .03219319/.03893122mm; including the identical unused-T-carry source corner79 gives .01687559–.07748665mm. Frozen-capture oracles match exactly and final-outer trial−anchor separation is zero.
- The same candidate-stiffness assembly paired with native endpoint recovery does not provide that outcome (representative64 pooled8.114–11.400mm). A blanket statement that changing stiffness either works or fails is invalid without the full update configuration. This normal factor is an entire recipe; AL tangent formula/stiffness is retained but its base normal cap/activation can change.
- FB normal with originalAL tangent and linear recovery also works; internal-variable carry is unnecessary in104/105. Radial tangents further reduce the tested FB/zero-seed motion. No bulk solve, changedPCGbudget, current-position cloth initialization or feature removal is needed for these positive results.
- Minmap also has repeatable low-motion combinations with radial tangents and physical history (152,158). Minmap/AL-tangent/history has low runs but an equivalent-source repetition reaches3.114mm; do not call that recipe reliably quiet. Changing history to zero is not universally beneficial, especially for minmap.
- NativeK/AL/linear/zero has tiny accepted motion but substantial unresolved trial−anchor separation (up to .726mm pooled), and is not recommended as convergence based on quietness. All selected saved-frame triangle/box checks show zero intersections;138-repeat2 has one triangle normal turned beyond90degrees relative to its initial normal, which is not itself an element-inversion claim.
- Effects are conditional and repetitions vary, including identical numerical source under unused flags. This does not identify a unique continuum-physics cause or certify all scenes. Recovery is a stage-level intervention including projection/episode writeback/timing, not a separate ablation of every one of these suboperations. No production adoption or Franka acceptance was performed.

All requested six-factor combinations and their repeats are complete. The broader physical-stability/production-adoption ticket remains distinct; do not reopen this completed matrix or discard the verified positives.

### 2026-11-04 Common mechanism and Delassus clarification
- [x] Explain shared structure of the verified low-motion recipes and distinguish measured effects from causal hypotheses.
- [x] Check exact local compliance and effective normal stiffness formulas in the pinned case77 source and current coupled_contact coefficients.

The successful recipes highlighted above share local-compliance-scaled normal coefficients and frozen linear recovery followed by projection/writeback. This is an observed common structure, not a proof of universal necessity or sufficiency. Force seeding/carry and tangent laws are conditional modifiers rather than four unrelated algorithms. The local scale is s=Jn diag(Hbulk)^(-1) Jn^T, an approximation to the Delassus diagonal, not the exact diagonal Jn Hbulk^(-1) Jn^T. No bulk inverse is used. The tested plain-diagonal AL uses K=100/s, not K=1/s. FB candidate K=w^2/[1.01c+0.01w^2s], c=s(1-p/sqrt(g^2+p^2)), w=1-g/sqrt(g^2+p^2), p=s dt^2 lambda_internal. For a newly penetrating row with zero seed, K*s=4/1.05=3.80952; at g=0 with positive internal multiplier K*s=100. Thus FB changes state-dependent stiffness as well as providing a compliance scale; it is not uniformly soft. These formulas precede the episode weight and AL active-branch gate. Minmap active K*s=100, yet radial/history configurations also achieve low motion, so low stiffness is not a universal prerequisite. Plain 100/s AL+linear+zero has .268–4.357mm pooled range, whereas FB-candidate AL+linear+zero+normal carry has .0169–.0775mm; these recipes differ in state-dependent K/carry and cannot be summarized as merely using a Delassus diagonal. No new experiments or production changes for this explanation.

### 2026-11-04 Requested Franka transfer check (in progress)
User asks whether the AL/FB-candidate stiffness plus linear recovery combination
passes Franka. Explicit scope permits this test now. Independent experimental
contract: contact-franka-factorial-experiment.md. No production adoption.
- [ ] Verify sparse publisher against same-input verified dense sandwich algebra and disabled native neutrality.
- [ ] Run current 41x41 Franka double fold at5x10 with native and factors77/76, original6D bodies/controller, actual dt1/120, target cloth initial.
- [ ] Check full transport, trajectories, mapped AOT and produce synchronized video/results.

## 2026-11-04 Franka configuration correction
User: 原生是不会失败的. Accepted native is not disproved. The attempted Franka
003/native-r1 and zero-r1 used fresh examples, 6D bodies, DAT2, LSoff and adaptive
planning: WRONG comparison. Exclude them from native/candidate acceptance.
Correct fixture: immutable franka-combined model/motion, ABD, joint DAT, DAT8,
LSon, 5x10,1260frames. No production/AOT change.
- [x] Reproduce correct native and verify disabled neutrality:006/native and006/disabled. Both1260frames, all6300outers; accepted positions and ABD poses bitwise equal. Native transport passes both folds (12.390mm and5.861mm max hand-relative drift vs26.163mm existing limit). Cloth and dynamicABD target-initial witnesses pass everyframe.
- [x] Run candidate zero/history on those exact inputs and report both folds:006, all1260frames complete. Neither candidate passes both transport windows. Production adoption remains open/unapproved.
Adapter now uses ABD basis and post-line-search displacement for force recovery.

### Corrected Franka outcome (006, complete)
Native / zero-birth77 / history-birth76 first transport drift:12.390/14.538/122.441mm.
Second transport:5.861/266.572/479.638mm; existing limit26.163mm. Native passes both,
zero77passes first and drops second; history76drops first and misses second.
Same saved model and recorded joint targets, ABD,jointDAT,DAT8,LSon,5x10,RF,target.
All source/AOT hashes unchanged, actual controls match FP32 recorded targets,
6300PCG calls each. Disabled native trajectories bitwise equal. Updated adapter
sandwich preflight:200same-input dense/sparse oracle checks and disabled control pass.
Same camera/time video and raw audit:results/contact-checks/franka-factor-target-20261104-006/index.html.
This is failure of these transferred candidate recipes, NOT native Franka. It does
not identify a unique cause or prove that all normal-stiffness/linear-recovery
choices fail. No source/AOT or production algorithm modified.

## 2026-11-05 upstream FBA force warm-start check
User: 开启有振动吗？
- [x] Verify pinned external FBA source and actual warm-start code:959Python files match previous SHA256; restore exact0d6bb6f commit. Warp1.17.0 binary differs from previous lost /tmp installation, explicitly recorded; freshOFF q/pose/before/free/target reproduce previous bitwise.
- [x] Run fresh OFF/ON with unchanged target-initial sandwich200frames5x10, two repeats each; repeated trajectories bitwise equal percondition.
- [x] Compare repeated metrics, actual initialized model and video: fba-warmstart-20261105-001/index.html.
Original /tmp fork was removed; restore the exact recorded commit, not newer code.

Warm-start result: late relative-height range OFF0.0761231mm ->ON0.0796360mm
(+4.6%); second-difference RMS0.0200512 ->0.0350052mm (+74.6%). More alternating
frame-to-frame motion, similar small displacement envelope; no millimetre-scale
late vibration in this scene. Same model arrays, target entry every frame,
source hashes/currentAOT and unchanged5x10. Official switch carries lambda AND
omega for eligible unique particle/shape and rigid-contact rows; face/self rows
stay zero. Restored nonzero seeds summed across200steps:particle28295/32786 rows,
rigid1552/2402; actual intervention verified. Not an all-feature warm-start test
and not evidence that Vertex Franka history can be treated identically.

## 2026-11-05 Franka intervention audit (open)
User: actual intervention labels and results do not agree; check the hypothesis.
- [x] Compare006 source snapshots against current recovery/finish/scheduler.
- [ ] Verify actual native force recovery and history with read-only observations.
- [ ] Quantify candidate friction intervention on identical native input.
- [ ] Correct interpretation of experiment factors; keep drop cause unresolved.
Source finding: native already uses frozen linear force recovery, not nonlinear
endpoint force writeback. Candidate replaces normal coefficients AFTER constructing
AL tangential force using100/s normal clipping, leaving line search on original
buffers. Disabled neutrality does not verify those enabled semantics.

### 2026-11-05 wiring audit completed; interpretation corrected
Read-only `franka-wiring-audit-20261105-001` completes1260frames and matches006/native
q and ABD pose bitwise. Twelve first-outer samples reconstruct native mesh force
as projection(f-H J dx) with maximum error2.3841858e-7N; actual recovered force and
written history match exactly. Both folds pass. Production and AOT unchanged.
The earlier description of current native as nonlinear endpoint force recovery
is FALSE. Nonlinear endpoint evaluation remains for penalty growth, but its force
is replaced by the linear recovery buffer before writing history.

| id | severity | finding | evidence | suggested action | done-status | user-action |
| --- | --- | --- | --- | --- | --- | --- |
| FW1 | high | Recovery factor was described as nonlinear versus linear, though current native is already linear | recovery.py;contact_area.py:728;12 sampled native force checks | Correct labels; distinguish native coefficients from candidate coefficients used in recovery | done | |
| FW2 | high | Candidate tangential force uses100/s normal clipping before replacing normal force with FB-candidate K | franka_contact_factor.py:129-153;finger-audit.json | Use a coherent explicitly specified normal/tangent response in a separate controlled intervention | open | |
| FW3 | high | Candidate BSR/RHS differs from contact coefficients and initial forces still read by native line search | soft_linesearch.py:658-735;adapter only publishes BSR/RHS and final history | Establish a matching merit for any proposed production algorithm; do not attribute outcome solely to normal K | open | |
| FW4 | medium | Sandwich preflight verifies sparse publisher against the same composite formula, not against claimed native-tangent semantics | run_franka_factor.py:dense_oracle | Add independent constitutive invariants, not only implementation equivalence | open | |

FW2 quantified on identical NATIVE first-outer inputs (no candidate rollout):
zero-seed candidate f180 finger row31: fn=.00745343N,mu=1.6,cap=.01192548N,
ft=.31304425N. f870 row2791:fn=.01121388N,cap=.01794222N,ft=.47098374N.
The12samples have344maximum candidate cone-excess rows (allcontact scope);
maximum excess across rows=.56100982N. This is the assembled intercept, BEFORE
solving; the later projected output is not claimed outside the cone.
These observations establish extra/inconsistent interventions, NOT the unique
cause of006 dropping. The sampled native LS alphas are all1, so this audit does
not prove line-search rejection caused the drop. Carry within frames is not
sampled; samples intentionally cover only first-outers with both seed policies.

Full-factorial endpoint labels require reinterpretation: `endpoint` keeps native
recovered force from ORIGINAL input coefficients while the candidate publisher
has altered the matrix. `linear` writes force recovered using the candidate
coefficients. Under this source/AOT those arms do NOT isolate nonlinear versus
linear recovery. Low-motion trajectories remain valid observations; that prior
causal interpretation is withdrawn. The native Franka passing result remains valid.

Checklist above: actual recovery and same-input friction quantified; interpretation
corrected. Underlying candidate transfer/drop issue stays open.

## 2026-11-05 redo requested (in progress)
User: the experiment was wrong; redo it. Scope: correct AL normal/tangent
consistency and line-search contact work, repeat native/disabled/sandwich/Franka
at fixed original budgets and initials. No production changes.
- [x] Independent contact-work integral and coherent response validation.
- [x] Native/disabled equality; sparse/dense preflight.
- [x] Complete sandwich native,disabled,zero x2,history x2.
- [x] Full accepted Franka native,disabled,zero,history and comparison video.
- [x] Report actual outcomes without carrying old mislabeled causal claims.
Contract: contact-franka-factorial-experiment.md. Original native linear recovery
is fixed; the experimental change is candidate normal stiffness plus explicit
normal-variable carry and seed policy, propagated consistently to dependent
Coulomb clipping, assembly, linear recovery and contact work.

Redo initial results: independent576FP64 quadrature comparisons validate FP32
contact work (max1.0743e-8J); sparse/dense200outer preflight passes. Disabled
40frame and200frame trajectories bitwise native. Coherent sandwich late ranges:
native2.48195mm;zero15.85137/.51225mm;history.88328/9.10152mm. No repeated quietness.
Franka is continued ONLY as the user's explicitly requested redo of that prior
experiment, not as a successful sandwich-to-production acceptance. No tuning.

### Corrected redo COMPLETE — outcomes not accepted
Authoritative outputs: results/contact-checks/coherent-contact-redo-20261105-001.
Coherent candidate uses one normal force for Coulomb cap and normal/tangent
activation. Matching FP32 projected-AL contact-work integral; existing native
bulk/joint/ABD work and Armijo lengths preserved. No src or AOT changed.
Native/disabled run sequentially; corrected zero/history Franka processes ran
concurrently, as recorded in execution.json. No timing comparison is claimed.

- 576 independent offline-quadrature checks: maximum1.07427e-8J error.
- 200 sparse/dense frozen assembly checks; disabled controls bitwise native.
- All current native1260frame q/ABD poses also match006/native bitwise.
- Each candidate6300PCG calls,5x10,targetinitial,fullVT/EE,DAT8,LSon,1260frames.
- Candidate assembled Coulomb excess within FP32: zero2.384e-7N,history9.537e-7N.
- Native-work integration checks22each: maxzero3.725e-7J,history1.639e-7J.
- Neither candidate line search chose zero; reduced steps396/203 of6300.
- All per-run source/input/AOT/output hashes verify; no source changed mid-run.

| Franka path | First transport drift mm | Second transport drift mm | Result |
| --- | ---: | ---: | --- |
| Native |12.390|5.861|Both pass |
| Coherent K, zero force seed |19.711|350.029|Second fold drops |
| Coherent K, physical-history seed |119.329|479.944|First drops; second misses |
Existing per-fold drift limit26.163mm; no invented new gate. Full same-camera,
same-time video rendered; frame960visually confirms native remains holding while
both candidates are down. Videos decoded successfully.

Sandwich native2.48195mm late relative-height range;zero15.85137/.51225mm,
history.88328/9.10152mm. This includes drift; it is not a pure vibration amplitude.
The corrected recipe does NOT reproduce reliable low motion. Thus the prior
inconsistent recipe's low-motion result does not validate the coherent recipe.
Correcting the implementation inconsistencies did not eliminate Franka dropping;
no unique physical cause is established and no universal impossibility claimed.
Underlying stable-transfer issue remains OPEN. Do not promote this experiment.

FW2/FW3/FW4 implementation shortcomings are addressed in the new isolated
revision, with invariants/oracles above; old outputs retain their old semantics.
This closes the requested redo execution, NOT physical acceptance or root cause.

## 2026-11-05 native AL cleanup and commit
User request: fix native AL to linear recovery permanently, clean production code and commit.
- [x] Preserve accumulated native source/build dependencies as a separate baseline commit.
- [x] Remove discarded endpoint tangential-force evaluation from history publication.
- [x] Keep history force sourced only from frozen linear recovery plus projection.
- [x] Verify mesh/analytic-plane publication, penalty bookkeeping and recovery with focused tests.
- [x] Rebuild affected current AOT variants; include cleanup in the user-requested complete refactor commit.
No contact-law experiment, initial change, solver-budget change or scenario acceptance is part of this cleanup.

Focused checks: eight mesh history cases and eight analytic-plane history cases
pass, including recovered zero force despite endpoint activation and recovered
positive force despite endpoint inactivity. Penalty growth and history lifetime
checked independently. Zero-force assembly isolation and reactivation pass across
mesh/analytic and area-disabled/enabled cases. Current AOT builds updated38variants
in two scoped builds; recovery kernels remain unchanged. No full regression or
Franka/sandwich acceptance claimed. User subsequently requests ALL refactoring
committed, including tests/docs/build configuration; generated outputs excluded.

Final validation: 48 relevant AOT variants checked; 47 matched immediately.
The existing6D nonanalytic plane-recovery variant had a stale fingerprint and was
rebuilt separately, then passed verification (1checked,0discrepancies). The
zero-force isolation/reactivation test passed again against the final binaries.
All staged Python files parse; staged whitespace check passes. No generated
results, AOT binaries or caches staged. Full regression was not run.
