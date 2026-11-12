# Franka frame-history mapping diagnostic

## Both-low response control (2026-11-10)
User additionally requests both normal and tangent low. The automatic
`--tangent-stiffness-low-batch` includes the previous high-normal/old-tangent,
high-normal/matched-tangent cells and `fb_both_low`, two runs each with the same
fixed4+4 controls. In both-low keep the original tangent penalty kt and bound
normal response by kt before episode: d'=max(d,w²/kt), t'=t+(d'-d)p.
This is the existing consistent damped FB block with an input-derived bound,
not the historical4/(1.05s) constant cap. It changes normal F and K together;
do not describe it as only altering LHS or equate its trajectories to060 bitwise.
No physical history limit/decay/reset, no new friction coefficient or budget.
It is a requested diagnostic only, not restoration of a production response cap.
Independently verify d'/t' and tangent formula; report initial buildup/slip and
grasp for all three cells, retaining all repetitions.

## Static-friction establishment evidence (2026-11-10)
User requests direct lag/sliding evidence for the tangent-stiffness factor.
`validation_report.py --grip-establishment NEW_OUTPUT` reads060 only, verifies
complete outputs, equal inputs and the one-field configuration difference.
Plot all recorded outers at initial finger contact, physical recovered normal
and tangent magnitudes, saturation counts and normal-weighted relative tangent
displacement. The latter is recorded trial relative to frame-start positions,
not accepted frame-end slip. Separately follow a fixed set of material vertices
common to all four paths at their first shared loaded frame, expressed in the
finger's fitted affine coordinates from actual frame-end geometry. Validate
the body fit and report contact support coverage; fixed-patch travel after
leaving contact is not a contact-slip integral. Mark nonsaturated loaded rows
with nonzero tangent displacement as finite-iteration stick-law error, not proof
that every observed movement is nonphysical. No new simulation or algorithm edit.

## Tangent stiffness ablation (2026-11-10)
User requests ablation of high FB normal response versus inherited low tangent
penalty. `--tangent-stiffness-batch` compares retained uncapped FB against a single
default-off option `match_tangent_normal`: set the pre-saturation tangent penalty
to the same row's FB normal response before episode scaling. Use that penalty
consistently in tangent predictor, force, quadratic response, and frozen recovery;
do not change normal F/K, friction coefficient, projection, physical history,
initialization, cap/decay, target, geometry or5x10. This affects mesh and plane
rows alike and can decrease tangent penalty on rows with smaller normal response.
It is a parameter-coupling diagnostic, not an exact Coulomb derivative or a
production change. Four fixed native/disabled controls each, two repetitions
per cell, original420-frame first-grasp, automatic provenance and videos.
Before dispatch, same-input GPU checks must prove unchanged normal F/K and
independently verify both tangent laws, including saturated and inactive rows.
This specifically requested Franka diagnostic is not production acceptance.

## Normal response and tangent approximation error (2026-11-10)
User requests direct numerical-path analysis of whether high normal response
amplifies friction error and reduces grasp friction. The offline
`--friction-error` mode uses all recorded053 rows at90–150, holding history,
geometry, actual selected displacement and tangent predictor fixed. Reconstruct
the actual saturated quadratic recovery and compare it with evaluation of the
same disk-projection law at that endpoint and the SAME recovered normal force.
Separate tangent approximation from a changing cone radius and from rounding.
Scale only normal K by fixed factors .25,.5,1,2 in a same-displacement diagnostic,
holding normal F fixed; this is not a replacement law or a new physical solve.
The factor1 cell must match actual captured forces. Keep both fingers, signed
inward forces, opening/closing branches and original failed capture controls.
No production change, trajectory feedback, added cap or history reset.

## Explicit minmap grasp test (2026-11-10)

User explicitly requests testing whether the experimental minmap can grasp.
`--normal-law-batch` compares retained uncapped/no-loaded-decay FB with minmap,
both using nonzero transported physical history, repaired saturated friction,
target initialization, complete VT/EE, current AOT and original5x10. No bulk
inverse or additional solve. Minmap uses p=L directly (active w=1); do not apply
the FB-specific inverse to minmap. Its active normal response is100/s. The only
configuration flag difference is minmap; this law-specific input rule is stated
explicitly, not hidden as equal FB seed values. No first-outer force reset.
Use original420-frame first-grasp trajectory, native/disabled controls with four
fixed repeats each, two repeats per candidate, automatic provenance and videos.
No extra controls/retries after a mismatch. For the explicitly requested minmap
answer,036 continuation retains the failed bidirectional test and proceeds only
because EVERY disabled full-trajectory signature has an exact native match.
The unmatched signature belongs to a native repeat, not a disabled repeat;
this does not prove distribution equality. No tolerance, truncation or rerun is
used. A separate continuation record preserves that distinction. This diagnostic
continuation is not general production acceptance. This explicit requested Franka
diagnostic is not production acceptance or a replacement sandwich suite.

Isolated experiment authorized by the 2026-11-09 request to determine why
Franka fails. This is not a production policy or a mathematical equivalence claim.

Use the retained `fb_uncapped_loaded_history` settings as the reference. The only
candidate change is `mapped_frame_seed=False`; `frame_normal_seed=1` remains.
Thus the candidate passes the transported nonnegative physical normal history
as the frame-entry solve input without inverse conversion. It does not zero
that input, introduce a new force, or change the subsequent outer inverse.

Run native/disabled controls, then reference and candidate twice each on the
original 420-frame first-grasp prefix. Keep target, model/motion hashes, complete
VT/EE, thickness, saturated friction, no cap/no loaded-force decay, 5x10, RF,
DAT and the original enabled line search. Actual option dictionaries must differ
only in the named boolean. Native/disabled mismatch stops candidate dispatch.

Use current AOT and a fresh directory. Queue observations on the GPU and export
after stepping. The normal-history observer records the actual direct seed for
this candidate; zero-frame historical probes keep their prior interpretation.
Report all repetitions, first-grasp motion and pre/post-recovery force data.
This is neither a full double-fold acceptance nor proof that direct physical
history is the correct production variable. Its purpose is to separate inverse
conversion from deleting the first-outer normal warmstart.

## Read-only force audit

The separate `--force-audit-batch` performs no mapping intervention. Run native,
disabled, retained153 FB without detailed observation, then exactly the same FB
with detailed observation. Keep420frames and all settings above. Record every
control comparison even if full-trajectory nondeterminism occurs. Do not label
that comparison passed. New observations may describe the FB trajectory only
when its observed/unobserved full trajectories match. No alternative algorithm
is dispatched and this is not acceptance. Queue row force, geometry, history and
selected relative displacement on the simulation stream, export after stepping.

## Frozen sparse solve audit

Following failed full-trajectory observation equality, isolate the linear solver
without comparing different nonlinear trajectories. The `--frozen-pcg-batch`
records the four fixed actual sparse systems (1,1),(89,1),(90,1),(120,5) in one
unchanged retained153 trajectory after controls. Copies are GPU-only during
stepping. After the trajectory, a separate solver repeats each identical system
20 times, restoring its exact RF history before every10-step solve. No result
feeds the trajectory. Record all repeat differences and original displacement;
these can locate nondeterminism but do not prove it causes first-grasp failure.

Native/disabled controls omit optional grasp-force observations; both still
capture full trajectory, commands, trial/anchor hashes and line-search alpha,
with the identical strict420-frame bitwise gate. Both compared FB branches use
the same grasp and history observations. Earlier controls with observations
are retained as failed checks, not relabeled. This isolates disabled adapter
installation from the optional read-only observer setup.

The frozen audit also exports the original AL sparse matrix/RHS and the FB row
force/matrix replacements from the SAME actual state. Offline CPU sparse direct
solves compare these two linearizations on identical geometry and bulk terms;
they never feed the simulation. Decompose displacement differences by the exact
identity A_FB*(x_FB-x_AL)=(b_FB-b_AL)-(A_FB-A_AL)*x_AL. Group the stored row
contributions by plane/finger and normal/tangent. Reconstructing A_FB and b_FB
must match the captured operator, and grouped terms must sum to the total before
interpretation. This locates linear-response differences, not whole-trajectory
causality or an authorized production change.

## Rigid-body plane response isolation

The frozen-system audit shows large post-solve unilateral projection changes on
the finger/ground rows. Isolate this component with `--body-plane-batch`: retain
all FB rows except rigid-body/analytic-plane rows, which use the existing AL
force and saturated tangent response with their existing penalty and the SAME
non-decayed transported physical history. Do not remove rows, zero history,
change thickness, alter target, add cap, or change budget. Keep frozen recovery,
projection and all outer scheduling. A default-false option gates this isolated
experimental substitution; no production default or native source is changed.
Native/disabled strict420-frame controls precede unchanged FB and the single
component replacement, two repeats each. Actual option dictionaries may differ
only in that option. Preserve failure and show all videos. This is a causal
probe, not a proposed heterogeneous production contact law.

## Cloth-contact response cross check

After the rigid-plane-only substitution failed, use `--contact-response-batch`
for a fixed2x2 of mesh response AL/FB and cloth-plane response AL/FB, leaving
body-plane FB unchanged. Add one all-AL response cell as a composition check.
Every cell retains physical history without loaded-force decay, and all geometry,
iteration and saturated friction settings. Mesh AL uses the original episode
factor, original penalty and transported physical history. No contact is removed.
The two new switches are default false. Two repetitions per cell follow strict
full native/disabled controls. Optional grasp observations are equal across
candidates; do not apply the FB-only scalar observer oracle to AL-substituted rows.
This diagnoses response ownership, not a production mode selection.

## Cloth-plane stage isolation

The fixed `--plane-stage-batch` compares retained FB, cloth-plane AL on all
outers, cloth-plane AL only on the first outer, and cloth-plane AL only on later
outers. Two repeats per cell follow the same strict420-frame controls. The
substituted response always uses the same nonzero transported physical history,
original penalty and saturated friction; no history is cleared when switching
response. All mesh and rigid-plane rows stay FB. The stage selector is an
isolated diagnostic, not a proposed production schedule. It separates frame
initialization effects from later nonlinear iterations without changing budget.

For this stage batch, use a predeclared four native and four disabled repeats.
Require identical actual inputs/numerical files and unchanged disabled dispatch.
Compare complete trajectory signatures (q, poses, commands, trial, anchor and
line-search alpha) exactly: every observed signature on each side must have a
bitwise-identical counterpart on the other side. Keep each original paired
validation, including failures. Any unmatched signature stops intervention
dispatch; no tolerance, truncation, deletion or retry-until-match is allowed.
This is a bounded observed-repeat-set control, not proof of all possible GPU
trajectories or identical empirical frequencies. Earlier single-pair failures
are retained and are not relabeled passed.

The offline frozen response audit also splits the cloth-plane AL substitution
into normal-only versus tangent-only F/H changes at the identical captured state.
Those component hybrids are linear diagnostic systems, not contact laws for
simulation. Use the actual depth-offset branch and non-decayed captured history.
Report direct linear residuals and post-projection forces separately.

The offline `--plane-iteration` diagnostic holds the captured bulk, mesh-contact
and all tangent F/H fixed, and varies ONLY analytic cloth-plane normal forces.
Its reference is the sparse convex QP with those same plane inequalities. Compare
the existing retained FB update and existing AL update, both starting with actual
nonzero captured history, using sparse direct solves for50 offline iterations.
No result feeds a simulation; these are not additional physical outers or a
replacement full Coulomb/geometry problem. Verify the reference KKT residual and
the first FB row coefficients against the capture. This can refute a local
normal-solver hypothesis but cannot certify the nonlinear grasp trajectory.

## Grasp-loss observation

`--grasp-loss-batch` compares existing retained FB, existing cloth-plane AL, and
existing mesh+cloth-plane AL (two repeats each), after fixed eight-by-eight
exact repeat-set controls (all outcomes retained, no automatic extension). No new force law or setting is introduced. All
candidates queue the same read-only row observations at frames185–220, every
outer: row identities, normals, history, frozen force/response, selected relative
displacement and recovered force. These describe each observed trajectory; do
not claim bitwise equivalence to earlier unobserved trajectories. Keep all
outcomes and confirm any suspected arithmetic error on the captured identical
inputs, not by comparing evolving trajectories alone. FB counterfactual fields
in the observer are not an assembly oracle for AL-substituted rows.

## Historical cap on identical saved inputs

`--normal-law-audit NEW_OUTPUT` reads the same020 snapshots only. Separate the
captured native AL response from a counterfactual AL response using exactly the
FB row's physical history and stiffness. Verify the identity
`F_FB = episode*L - K*g - episode*L*c/d` when `w*p=L` and retain reconstruction
errors. The same-stiffness counterfactual changes the intercept and recomputes
the inherited saturated friction consistently; it is a frozen sparse-system
diagnostic, not a new trajectory or proof of a successful minmap configuration.
Report actual native versus FB stiffness rather than equating algorithms by name.
Also evaluate the projected AL branch with that same stiffness, and with native
stored stiffness on the same retained history. Keep these distinct from the
unprojected affine diagnostic and from the captured native AL (frame decay).

The saved-data `--cap-components NEW_OUTPUT` extension enumerates all eight
combinations of the cap's normal affine force, normal curvature, and tangent
force/curvature changes on each saved020 system. Six mixed cases are sensitivity
calculations only, not complete proposed solvers. Keep the two complete endpoints,
input reconstruction and direct residual checks. Report fixed-material one-step
increments and projection equilibrium defects in a fresh output directory.
No trajectory, production algorithm, baseline or solver budget is changed.

The offline `--cap-compare` analysis re-evaluates the existing historical
cap=4/1.05 on the saved020 systems, without changing any live trajectory or
production code. Reconstruct the uncapped force and saturated tangent response
from the saved physical history, gap and contact-free bulk diagonal first;
retain and stop interpretation of any snapshot failing this reconstruction.
Then compare uncapped versus historical capped F/H by sparse direct solves on
identical bulk, geometry and history. Report post-projection forces and their
normal/tangent directions separately. This is a frozen linear-response diagnosis,
not a new simulation or a claim that cap repairs the full grasp.

The saved-data `--friction-path` arithmetic audit may inspect016's actual observed
trajectory independently. This does not pass or supersede its failed
observed/unobserved equality check, and cannot attribute differences between
those trajectories to an intervention. Reconstruct every sampled tangent
assembly and accepted linear recovery from the recorded inputs before using it.
At each recorded endpoint, compare the same projected tangent predictor with
frozen versus recovered normal radii; neither comparison feeds simulation or
constitutes a self-consistent alternative solution. Preserve both fingers'
closing-direction signs, all sampled outers, and contrary evidence. This scope
is a single-path arithmetic diagnosis, not the paired force-audit experiment.

## Physical-history friction-radius diagnostic

This is an isolated causal test, not production adoption. Compare the retained
uncapped FB/no-loaded-decay baseline with one boolean intervention: evaluate the
frozen Coulomb radius from the transported physical normal history instead of
the normal Schur affine intercept. Use that radius consistently for tangent
force projection, activity and the existing saturated tangent response. Normal
F/K, history mapping, final projected recovery, geometry, target, full VT/EE,
DAT/RF, line search and5x10 remain unchanged. No cap, zero seed, momentum or
additional solve is introduced. Newly unloaded/zero-history rows have zero
history radius; retain and report any resulting delay or failure.

First run the fixed-row GPU oracle: normal F/K must be bitwise unchanged,
tangent F/H must equal the independent fixed-radius formula, default false must
match the original formulas, and the usual final cone projection must hold.
The automatic420-frame batch uses the existing predeclared four native plus
four disabled complete-signature control, then two baseline and two candidate
repetitions. Any unmatched control signature stops candidates. Preserve all
failures; no automatic repeat extension or retry. Candidate completion is not
acceptance. This new intervention does not reclassify029 or earlier failures.

## Frozen recovered-force work audit

The offline `--recovery-work` mode reads the existing020 sparse snapshots and
actual pre-search PCG increments. Remove captured contact affine terms from the
same matrix/RHS, integrate the directional work of each row's actual frozen
linear recovery followed by its unilateral/Coulomb projection, and add the
remaining bulk quadratic. Split at normal and cone crossings; check independent
quadrature orders and the unprojected matrix identity. Compare the saved search
alpha with this curve. Preserve original AL search scores separately. This is
not the full nonlinear implicit-Euler energy, does not update geometry or DAT,
and does not prove a trajectory fix. No simulation or new step selection.

## Matched AL/minmap implementation audit (2026-11-10)

User requests actual code comparison at identical state, stiffness and physical history.
Use saved020 inputs, production projected_force GPU macro and experimental evaluate
GPU kernel. Isolate the row comparison from lifecycle: identical physical history
and tangent predictor, no reset/decay or history inverse, same episode, damping and
selected displacement. Match active K by choosing diagnostic s=100/k; this is an
offline matched-input probe, not a proposed bulk compliance or a trajectory change.
Compare actual full vector F/H, their assembly through the saved J, and projected
linear recovery at the same saved PCG displacement. Preserve raw minmap negative
affine forces; separately zero its nonpositive normal branch offline to test whether
this accounts for the difference. Do not write this transformation to production.
Also verify the macro and Warp AL control agree and inspect lifecycle differences
separately. Fresh output, record source/input hashes and raw per-row data. No scene
acceptance, simulation rerun or new AOT.

## First versus subsequent outer response diagnostic (2026-11-10)

Retain the current nonzero-history FB baseline and no loaded-force decay.
The only factors are whether the historical response cap4/1.05 applies at
frame entry and whether it applies at subsequent outers. Four combinations:
none, first only, later only, all. History inversion/transport, tangent history,
saturation, target, complete contacts, material, DAT/RF/search and5x10 are fixed.
This cap changes its matched F and H together, not only H; do not interpret it
as a pure stiffness-versus-affine-force separation or as a production repair.
GPU row tests must prove untouched stages equal the uncapped baseline bitwise
and touched stages equal the all-cap baseline, for positive/negative/zero gap
and first/later outer. Default stage0 means all, exactly preserving old options.
Automatic420-frame first-grasp diagnostic, four fixed native+disabled controls
each and two repeats of four candidates. Full bidirectional signature check
must pass before dispatch; do not retry or expand repeats after mismatch.
Fresh output with actual source/AOT/configuration and automatic videos; no old
launcher, no production algorithm change, no frame force reset.

## Same-input cap convergence residual audit

Read the four existing020 sparse captures only; evaluate uncapped and historical
cap responses with identical geometry, bulk, history and sparse direct solves.
No trajectory feedback or new physical iteration budget. Check the common bulk
force equilibrium before and after physical projection separately. Report soft
force residuals in N and rigid generalized residuals separately. Compare normal
complementarity with the common residual min(g/s,physical_normal_force), retaining
raw effective-gap violations and force-gap products. Use the same s for both
methods, exclude zero-J rows from dynamic statistics, preserve raw row arrays.
Effective gap includes the existing offset and is not literal mesh penetration.
This one frozen update does not certify full Coulomb/nonlinear trajectory convergence.

## Frozen projected-force equilibrium reference

User requests active-set reference diagnosis without cap. Use all four existing
020 systems, unchanged bulk, frozen geometry, uncapped F/H, friction and history.
Solve B*x-q-J^T P(F-H*J*x)=0, where P is exactly the existing sequential
unilateral/disk projection. This includes normal activation/deactivation and
normal-dependent friction radius, without deleting VT/EE or changing stiffness.
It is a reference for equilibrium with the frozen recovered-force map, not a new
implicit-Euler objective, nonlinear FB convergence, geometry update or production
solver. No trajectory feedback or added production iteration budget.
Use sparse semismooth Newton with the exact piecewise projection derivative,
residual backtracking and a bounded iteration count. Report failures rather than
substituting a different law. Validate the no-projection linear endpoint against
043, projection identities and Jacobian directional checks. Report absolute soft
force balance, generalized body residual, projection changes, complementarity,
fixed material increments and all iteration traces. Initial point is the uncapped
linear solution; no history reset. Fresh outputs and source/input hashes required.

## Repeated frozen-geometry contact iteration

Read the same four020 states and compare uncapped/capped FB from identical
nonzero physical histories. Freeze bulk, contact Jacobians, normals, row set,
offsets, compliance and stored tangent penalty. Refresh FB at the current gap
with the existing physical-force inverse every iteration; update tangent force
using displacement relative to the captured frame origin (not incremental slip).
Recover/project and carry force, with the existing episode update. Solve each
linear system sparsely and directly; retain all100 iterations or stop only when
normal complementarity, tangent fixed-point and force equilibrium converge.
Verify iteration-zero force/response against captured GPU rows. Compare iterations
1/5/20/100 and converged endpoints if present. This deliberately omits geometry,
DAT, line search, RF and penalty growth, so it diagnoses a frozen local iteration,
not native outer convergence or a production/Franka acceptance. No trajectory
feedback, initial-force reset, production change or new AOT. Fresh output only.

`--iteration-breakdown` adds read-only attribution to the repeated contact
iteration. Its full recorded trajectory/residuals must match047. For each next
step, use the actual new matrix and an adjoint solve for mean front-vertex Y.
Split the RHS into prior projected equilibrium residual, old-linear versus
projected force, force re-evaluation at the new position with OLD history,
and history/episode update at that same position. Split the last two by normal/
tangent and contact group, and retain row-level contributions and identities.
Projection and prior equilibrium terms must cancel to the previous linear solve
residual. This is an exact attribution of the frozen reference step, not a new
algorithm or proof of whole-trajectory causality. No additional simulations.

## Actual closing-stage link to grasp outcome

Read all eight040 candidate trajectories and their existing GPU grasp observations.
Validate original provenance/output hashes and retain the original repeat-control
scope. Report frames90–150 (closing, before lifting) and all frames in CSV. For
each finger, measure adjacent-outer material-vertex support toggles only where
the vertex has candidate contact in both outers. A supported vertex means at
least one positive-normal row; this is NOT a row-identity active-set count.
Report net recovered tangent force toward the finger gap, its sign changes,
fixed material patch heights and frame300/330 outcome heights. Include all stage
variants and their counterexamples, not only capped successes and uncapped
failures. Temporal association and048 local attribution do not together prove
whole-trajectory sufficiency. No new simulation or candidate algorithm.

## Actual force-release capture

The authorized read-only force-audit batch now captures all90–150 closing frames,
plus its existing context frames. Append the existing offset, surface bound and
actual trial endpoint relative position after displacement application and before
DAT to the GPU-only row observer. Retain the original normal, force, Jacobian
selected displacement and vertex coordinates. No CPU observation during stepping.
Unchanged native/disabled and observed/unobserved controls remain required and
failures stay visible; never identify a fresh event as040's exact28-row event
unless the saved trajectories/observations match. Classify each actual row loss
by linear recovered force, frozen-plane gap at actual trial, physical vs offset
gap, and the next observed row where available. A positive separating gap is
not itself proof that the proposed step is physically correct. No force gating,
clipping change, cap, history reset, new iteration budget or production edit.

The `--release-gap` offline report preserves the full failed controls. Compare
captured selected J-displacement with actual trial endpoint relative motion;
verify normal recovery and offset gap separately. Where the next outer retains
the exact ordered feature IDs, reconstruct the preceding endpoint using OLD
weights and next-outer vertex positions, and verify it against the direct capture
before attributing gap motion to cloth versus rigid vertices. All capture frames
are retained. Samples109/3,110/4,135/3,147/2 are examples from the NEW050 trajectory,
not a reproduction of040/110/2. No new physical acceptance or force-reset rule.

The force-audit observer also captures complete sparse inputs at (frame,outer)109/3,110/4,135/3,147/2, plus actual selected displacement and pre/post trial
vertex positions. Copies are queued on GPU, export only after stepping; no replay
is fed back. Offline adjoint decomposition attributes the actual fingertip-Z
step to the captured bulk RHS, grouped normal/tangent contact RHS and the saved
linear residual. The bulk includes joints and inertia and must not be labeled
as either separately. Verify the sum, selected-step geometry and source hashes.
Controls remain mandatory and failures visible; exact same-input algebra can
explain only that captured trajectory, not unmatched050 or comparative causality.

For those same captured fingertip systems, --finger-projected reuses the existing
frozen projected-equilibrium reference Bx-q-J^T P(F-HJx)=0. Report fingertip-Z
as well as soft and body residuals, retaining all outcomes. This tests whether
projection consistency changes the upward step, not complete nonlinear FB
convergence or full trajectory success. No new simulation or physical rule.

Compare the recorded fingertip positions with ideal forward kinematics from
the saved joint frames and actual commands. Verify initial geometry first;
this is a read-only geometric reference, not a change to drives or a dynamic
equilibrium claim.

The finger-motion report also solves the captured original AL matrix/RHS on
the identical state and selected alpha. Attribute FB-minus-AL displacement via
A_FB*(x_FB-x_AL)=(b_FB-b_AL)-(A_FB-A_AL)*x_AL, using stored delta row curvature
and force. Check the sum and capture rounding separately; do not call this a
whole AL trajectory or a stiffness-only intervention.

On each saved AL and FB displacement, separately evaluate both captured normal
affine responses. This is a 2x2 same-input algebra check only, not a hybrid
trajectory. For released rows report F, K and F/K (frozen zero-force displacement),
never call F/K a geometric contact radius or propose it as a new cutoff.

## Controlled normal-intercept/response audit
User requests controlled variables (2026-11-10). On all four053 systems,
--normal-factorial crosses saved AL/FB normal intercept F and response K only
for finger-cloth rows. Keep bulk, geometry, history, other rows and all tangent
F/H unchanged. Compare recovery at the original FB direct displacement and
a separate direct solution for each variant. Assembly/recovery share F/H.
The FB/FB disabled cell must exactly reproduce the captured matrix/RHS and
original direct solution. This frozen linear diagnostic is not a new contact
law: tangent radius is intentionally frozen in assembly; final physical cone
projection remains identical. No simulation, production edit or acceptance.

## Normal response scale origin (read-only)
On the same four053 inputs, `--normal-scale` matches captured row IDs to the
actual GPU normal-history probe. Verify F/K from actual gap, scale, episode and
seed lifecycle in captured provenance (including zero-birth and carry flags).
Reconstruct contact-free bulk diagonal from saved AL matrix minus saved contact
curvature; compare G diag(B)^-1 G^T with captured scale. Split soft/body terms,
and K into episode, inverse scale and dimensionless FB derivative factor.
Mass-only soft denominator is diagnostic only, not a replacement solver.
Preserve original failed trajectory controls and exact configuration, without
changing any trajectory, AOT, coefficient or physical acceptance.

## Finger normal constrained reference
For the user's separation-correctness investigation, --finger-normal-reference
uses all four053 sparse inputs. Replace only finger-cloth normal affine terms
by exact frozen inequalities g+G*x>=0; keep all other terms, including tangent
F/H, unchanged. Use the existing effective-gap convention. Solve the convex
quadratic reference offline and check raw stationarity, feasibility, dual sign
and complementarity. Reconstruct the disabled full matrix/RHS before replacing
anything. Report normal relative displacement split into soft/body contributions
and frozen gap/load for each row, along with fingertip movement. Retain all
samples and original failed trajectory controls. This is not full nonlinear
Coulomb/geometry convergence and not a proposed production algorithm; it can
only judge the normal step under the frozen other responses.

## Actual trajectory onset, without frozen-system acceptance
User rejects linear-system accuracy as the grasp criterion. --motion-onset reads
040 native repetitions and all eight stage variants. Validate identical model,
initial positions, target commands, dt and budget, plus original controls/hashes.
Track the same preselected material patch (049) and each finger in actual frame
positions; align recovered forces at all five outers with those frames. Report
first persistent native/candidate motion differences at explicit descriptive
thresholds (not acceptance gates), all repeats/counterexamples and full curves.
Separate saved frame-end geometry from outer force observations: do not invent
outer positions. No new simulation, parameter changes or production adoption.

## Recorded tangent-force lifecycle
--tangent-lifecycle reads actual053 GPU history/force-details over all90–150
frames and five outers; no equation solve, new simulation or state feedback.
Reconstruct physical history, actual seed/reset rules, tangent predictor,
assembly cone projection, selected-displacement linear recovery, and final cone
projection. Verify against stored assembled/recovered vectors. Match unique
ordered feature identities across adjacent outers to distinguish surviving,
disappearing and new rows, explicitly retaining ambiguous duplicates. Report
signed force changes and magnitudes separately; do not call iteration sums an
impulse. Keep053 observation-control failures and do not identify its rows as
040's successful/failed paired trajectory. No proposed physical fix is implied.
