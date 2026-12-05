# Low-stiffness contact force buildup: isolated research

Ninth experiment: same projected-force potential, quadratic majorization.
--tangent-majorizer-audit runs native/disabled then four repeats of the same
coherent control and a tangent-only majorizer. The candidate uses
e*kt*min(1,R/|z|)*P instead of e*kt*P, with zero for R=0. Force evaluation,
normal response, physical history and final projection are unchanged. The
weight is analytically determined, not a tuned softening coefficient. The
majorization proof holds for fixed radius/history/geometry; it does not promise
descent after refreshing normal/history or final physical projection. Verify
tangency and the global upper bound, PSD and same-control identities first.
All other conditions and failure handling are those of the eighth experiment.
Repeat the sandwich batch with the existing read-only GPU buildup observation
to check sensitivity to instrumentation. After matched sandwich/video checks,
run_franka_gpu.py --tangent-majorizer-batch runs native/disabled then two full
1260-frame repetitions of old coherent/candidate plus one unobserved candidate.
Original Franka model/motion/ABD/jointDAT/searchON/dt1/120/5x10 stay fixed.
Record first-grasp buildup, holding, release and complete folding trajectory;
the unobserved run checks a known execution-timing sensitivity, not a new factor.

Eighth experiment, user goal2026-11-06: saturated tangent derivative audit.
The immutable control is fb_cap_coherent_outer. The candidate changes ONLY
the tangent matrix to the derivative of the same projected force with the
assembled normal force/radius held fixed during each outer. No change to force
evaluation, kt, normal cap, physical history mapping, final recovery projection,
geometry, search OFF, target initial, RF or5x10. No bulk solve or extra iteration.
At the disk boundary choose the inner generalized derivative, at zero radius
choose zero. Both choices and their limiting behavior must have unit checks.
Use --tangent-derivative-audit for native/disabled then four matched repetitions
of control/candidate. A numeric failure is recorded with partial trajectory and
does not suppress the other cases; baseline/disabled failures still abort.
Disabled candidate flag reproduces the old endpoint exactly. Run a second fresh
process before claiming repeatability. The frozen-radius approximation and final
projection remain explicit; this is not the full coupled Coulomb Jacobian.

Reproduction diagnosis authorized by “查” (2026-11-06):
`--coherent-repeat-audit` repeats the existing matched pair
`fb_cap_outer_both` / `fb_cap_coherent_outer` six times each, automatically,
after native/disabled equality. Only the already-defined tangent cone/activity
policy differs. No formula, response cap, history, input or iteration change.
Run independent processes; retain every result including delayed failures.
This diagnoses repeatability and does not authorize a production correction.

For the same diagnosis, `--tangent-split-audit --observe-buildup` splits that
existing composite tangent switch into a2x2: force-disk radius uses AL/FB
normal; tangent curvature activity uses AL/FB normal. Four repetitions each,
with native/disabled first. Cap, physical normal continuation, frame history,
kt, recovery, geometry and5x10 remain fixed. The two mixed cells are diagnostic
interventions only; neither is a proposed production formulation. Disabled
split switches equal the existing inherited policy, both enabled equal the
existing coherent policy, checked on identical rows before trajectories.

User authorized this new research goal on2026-11-06. No production adoption.
Keep target initialization, complete VT/EE, fixed model/dt/RF/DAT and5×10.
The initial reproduced sandwich low-stiffness comparison uses search OFF, as
in the existing automatic-003 positive; do not mix it with search-on075.

First controlled diagnostic:
- Pin existing FB-normal + AL-tangent, zero-birth physical seed variant exactly,
  including its historical tangent cap computed before FB normal replacement.
  It is a composite baseline, not proof of a single-factor stiffness remedy.
- Compare only normal internal carry: prior internal multiplier versus current
  physical-history force initialization, keeping all other options identical.
- Observe frozen rows on GPU after assembly/solve and recovered rows before DAT
  reuses buffers. Export after the trajectory. No host solver-data transfers.
- Record actual signed gap, scale, normal stiffness, physical and internal seeds,
  assembled/recovered normal/tangent force, friction capacity, material slip,
  body grouping, persistent row keys and continuation status.
- Native/disabled physical equality, observed/unobserved equality and independent
  repetition are prerequisites to interpreting outcomes. No new success gate.
- Any accelerated update must separately specify its equations and demonstrate
  it has not merely increased the effective primal response. This first probe
  changes only an existing seed policy and is not yet a proposed acceleration.

Entry: run_al_initial_reproduction.py --force-buildup [--observe-buildup].
It runs native/disabled controls and both normal-carry policies automatically.
Use fresh outputs and repeat in independent processes. No Franka until sandwich
passes. No force-equilibrium or physical acceptance follows from execution alone.

Second isolated experiment: fixed low normal penalty with force extrapolation.
This is an AL candidate, not a relabeling of the FB reference. The FB reference
remains in every automatic batch. Keep the existing AL tangent and its clipping
against this candidate's assembled normal; native separation damping and episode
weight stay unchanged and are separately observed. No matrix preconditioner,
geometry, initial position, or contact detection changes.

- Set the normal penalty to (4/1.05)/s, where s is the existing positive-clamped
  bulk-diagonal contact scale. It is independent of the force seed.
- Cartesian factors: reset/retain physical force history at frame start, and
  normal extrapolation beta=0,0.5,1 inside the frame. Tangent history follows the
  reset/retain factor; tangent force is not extrapolated.
- Use the last two physical force vectors of the same consecutive contact row,
  expressed on the current normal. Extrapolate only when consecutive within
  this frame; retain the standard last physical force otherwise. Clamp the
  predicted normal multiplier nonnegative. Previous force storage is overwritten
  once after recovery, never aliased to the live native history buffer.
- Assemble AL normal force from this frozen predictor, use that same derivative
  in primal solve and linear force recovery, then project onto the force cone.
  Extra work is a vector read/write and scalar predictor per row, no extra solves.
- `--low-force-acceleration [--observe-buildup]` schedules all six combinations
  plus native/disabled and unchanged FB reference. Do not select a winner from
  tiny metric differences; require actual support/slip and equal-scale videos.

Third isolated experiment: FB with a bounded normal response and frame warm start.
Keep the existing FB/AL-tangent reference unchanged. Explicitly compare a new
FB normal-response cap alone, then the same cap with half/full previous physical
normal force as first-outer seed. AL tangent seed/cap ordering stays exactly as
in that reference; only the FB normal is changed. No tangent warm start claim.

Cap K/episode at (4/1.05)/s at EVERY outer, not just initialization, so warming
cannot restore the original high FB derivative later in the frame. Implement
this as additional damping on the dual increment in the same FB linear system:
increase its normal diagonal D and adjust its RHS by the same D increment times
the current internal multiplier. Preserve the nonlinear FB residual and the
consistent primal elimination and linear recovery. No inactive-gap gate.

First outer only: p=gamma*max(n dot native_history_force,0), gamma=0,.5,1,
where p=dt² times internal multiplier. Later outers retain the normal internal
variable as in the FB reference. Native history key matching is unchanged.
`--fb-force-buildup [--observe-buildup]` runs native/disabled, unchanged FB,
cap-only, capped half warm start and capped full warm start automatically.
Same target/fullVT/EE/dt/RF/5×10, no extra solves or preconditioner. If the cap-only
baseline loses low vibration, do not call warm-start differences a solution.

Fourth factor: physically matched FB normal seed. The third experiment's raw
p=gamma*normal_history is an INTERNAL-variable seed policy; it does not preserve
that fraction of physical force when w differs from1. Retain these raw controls.
Add mapped half/full seeds satisfying w(g,s,p)*p=gamma*max(n dot history,0).
Solve this scalar monotone mapping by24 fixed GPU bisections at frame start only;
these are extra scalar initialization work, not additional primal/dual outer or
PCG iterations. No per-outer host reads. All force derivatives remain capped as
above. Add both mapped cases to the automatic --fb-force-buildup batch.

Franka transfer after sandwich motion/geometry audit: use the immutable existing
Franka model/motion and its own original dt1/120, ABD12, jointDAT8, line search
on, target initial and5×10. No retuning of cap, gamma, material or motion.
Automatic `run_franka_gpu.py --buildup-batch --output DIR` runs fresh native and
disabled controls first, then independent repeats of FB reference, capped reset,
mapped half and mapped full. Queued GPU grasp observations include normal/tangent
force and cone capacity, supported material points and relative slip, plus actual
normalized normal derivative. Source/AOT identities must match every run.
No physical acceptance follows from process success. A second-grasp miss after
changed folded geometry is not independently a first-grasp failure.

Fifth isolated experiment: distinguish physical normal continuation within a
frame from first-outer tangential initialization. Use a2x2 Cartesian batch:
normal continuation=existing internal variable / remap previous physical normal;
first-outer tangent seed=zero / previous physical tangent. All four use the
same capped FB normal with mapped full first-outer normal force. Keep the
unchanged uncapped reference and capped reset controls. These are hypotheses,
not a claim that either is the cause of the092 slip.

For consecutive rows after the first outer, the remapped variant recomputes
p from w(g,s,p)*p=max(n dot history_force,0) using the existing scalar mapping.
It changes the evaluation variable, never overwrites the assembled/recovered
force. Nonconsecutive-row policy stays unchanged. The tangent factor adds the
previous physical tangent to the AL tangent predictor only at frame start,
before its existing cone clip; its normal predictor/normal FB mapping remain
unchanged. Later tangent updates, clipping order, episode and history management
are unchanged. Same frozen F,H assemble and recover; no extra physical solve.

`run_al_initial_reproduction.py --fb-physical-buildup [--observe-buildup]`
schedules native/disabled, reference, capped reset, and all four factors.
Two independent batches precede any Franka transfer. Report scalar mapping
work every outer as overhead, as well as actual K and actual represented seeds.

After the sandwich gate, `run_franka_gpu.py --physical-batch` screens the same
four factors through the unchanged first420frames (including first closure,
lift and hold through commanded release), plus native/disabled and FB reference,
with two independent repeats per experimental case. The child flag
`--first-grasp-only` selects only this fixed prefix, recorded as planned_frames;
all controls use the same prefix. It changes no dt, per-frame budget, controller
sample or initial state. This is a first-grasp screen, not full double-fold or
final acceptance; any promising candidate still needs the full1260frame transfer.

Sixth isolated factor: use the assembled FB normal for the AL tangent cone and
active response. Keep the composite reference unchanged. In the explicit new
variant, compute the same tangent predictor (including requested history), then
clip it against mu times the NEW FB assembled normal force, and enable the
existing tangent derivative iff that normal is positive. The normal FB residual,
cap and recovery are unchanged. Do not call the inherited composite formula a
proven cause before controlled trajectories. No new tangent stiffness value,
material/slip-origin update, friction coefficient or physical iteration.

`run_al_initial_reproduction.py --fb-coherent-buildup [--observe-buildup]`
automates reference, capped normal-only-history, the two tangent-history variants
with internal vs physical normal carry, and their coherent-friction counterparts,
plus native/disabled. Same low normal cap. Sandwich repeats precede Franka.

When the coherent-every-outer candidate passes sandwich repeats, automatic
`run_franka_gpu.py --coherent-batch` compares only that candidate, the identical
composite-every-outer control and uncapped FB reference (two repeats each), plus
native/disabled, on the same420frame screen. The coherent-frame-only candidate
is excluded if it fails sandwich. Read-only GPU response statistics additionally
count finger rows with positive FB normal but zero inherited AL-normal activity,
and record the corresponding physical normal/tangent force. No runtime writes.

After the420-frame coherent screen passes, `--coherent-full-batch` runs the
original1260-frame trajectory automatically: native/disabled, two independent
FB reference runs, two observed coherent-outer candidates and one unobserved
coherent-outer candidate. Same exact model, motion, dt, solver/AOT and flags.
Unobserved candidate still saves trajectory/initial checks; no force-observation
kernel is installed. No retuning based on a preceding run. Full trajectories,
first grasp/holding, motion/vibration, forces, gap and extra cost are audited
before any completion claim; second-grasp geometry alone is not a rejection.

Seventh experiment (user2026-11-06): matched cap/history2x2 including unloading.
Hold FB law, coherent AL tangent, physical normal mapping every consecutive
outer, zero initialization of nonconsecutive births, all geometry and5x10 fixed.
Only two factors vary: normal response cap0(off)/4/1.05(on), and frame-start
normal AND tangent physical history0(reset)/1(retain). All four explicitly use
physical normal mapping and coherent tangent, including the uncapped controls.
The cap/history-on case must exactly match existing fb_cap_coherent_outer options.
Native/disabled first, then two independent process repeats. Sandwich native
scene runs first; its failed cells remain failed and are not Franka acceptance.
The user's Franka buildup/unloading comparison is diagnostic: include every
cell to reveal regressions, not only favorable cells. Run the unchanged first600
frames, covering closure/lift/laydown/release before second closure; no timing,
position initial, controller, motion, material, contact or iteration changes.

Entry flags: AL --response-history and Franka --response-history-batch (children
--through-release). Freeze the grid once before running; no manual retuning.
Read-only GPU observations include frozen-row signed gap (distance minus radius,
without offset) and normal force on positive-gap rows, net normal reaction and
usual normal/tangent force sums. These trial-row gaps are not fresh closest
surface distances or committed penetration checks. Report force per outer,
force decline relative to commanded opening, time to10%/1% of pre-opening force,
last active-force frame, contact row loss and integrated remaining load. Ratios
are diagnostics, not new acceptance tolerances. Do not call early loss of grip
fast unloading. Do not call force persisting during supported contact adhesive
without checking separation. Compare actual finger opening and cloth motion.

User2026-11-06 requests the former varied sandwich surfaces through automation.
`run_al_initial_reproduction.py --surface-suite --output DIR` freezes a Cartesian
plan: flat/tilted/crease/curved/edge/sliding/impact/ground/fine-cloth × original/
centroid-split rigid facets. Each child runs native/disabled then two pairs of
coherent control and tangent majorizer. Retain target/fullVT/EE/200frames/dt.01/
5x10/RF/searchOFF; no production edits, old launchers, allocation or AOT fallback.
Reconstruct only the documented old geometry/material/velocity fixtures; compare
initial positions and topology against archived arrays before launching. The
old point-only allocation is excluded. Every child checks conditions and AOT;
failures remain visible, native/disabled mismatch stops its candidates. Offline
rendering and common metrics cover all cases; no tiny-motion acceptance cutoff.

## Heavy-body support transfer (2026-11-07)

User requests testing whether the existing capped normal response builds enough
support quickly for heavy bodies. Fixed automatic grid: upper mass .01,.1,1,10kg;
unchanged geometry and consistently scaled inertia; direct rigid/plane support
and original flat cloth sandwich. Preserve target, dt.01,5x10,RF,fullVT/EE,
200frames and searchOFF. Native/disabled controls per model, then two repetitions
each of the accepted capped FB/saturated friction configuration and identical
uncapped FB configuration. Only the cap differs between candidate pairs. No
retuning, time subdivision, mass-dependent thresholds or production edits. Failure data
remain retained. GPU-only observations record net vertical normal/tangent
reaction on the upper body, each outer's assembled normal response/cap and
committed body motion. Export once after stepping; do not confuse row force sums
with support or trial equilibrium with committed displacement. Report initial
force buildup, sustained support relative to mg, settling and drift/oscillation;
no universal mass guarantee inferred from a finite sweep.
