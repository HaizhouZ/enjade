# Coupled contact comparison in Vertex

Experimental opt-in FP32 reference, awaiting any separate production-performance
adoption. The user requires a corrected replacement with production-level
correctness on the sandwich, including impact and full motion. Low late vibration
alone is not acceptance. The ordinary AL/PCG default is unchanged.

## Selection and scope

`SolverSettings(coupled_contact=True, linesearch=False)` selects the COMPLETE
coupled direction and force replacement. There is no public normal-only or
partial-force replacement. An AL merit search with this FB step is rejected at
configuration because it is not a merit for the replacement equations.

The supported reference is eager, one packed mesh FEM/6D world without joints,
MPM, affine bodies, analytic primitives or area weighting. Unsupported cases and
CUDA capture are rejected explicitly. Host NumPy/SciPy FP32 bulk factorization
is intentional reference work; no optimized GPU-performance claim is implied.
No Newton runtime dependency or manual FP64 enters the implementation.

## Outer workflow

1. Consume the current Vertex matrix/RHS, live mesh rows and analytic-plane rows.
2. Remove the native AL force and Gram with the CURRENT native row geometry,
   recovering the current material/inertia bulk. Material/inertia assembly and
   their trial point/target remain unchanged; the bulk is not replaced by PD.
3. Admit newly detected keys to this integration step's contact row cache. Store
   their support, normal, prior-position reference, offset and generalized
   Jacobian once, at first appearance. Preserve admitted rows for the rest of the
   integration step even when native nearest-feature publication replaces a key.
4. Evaluate those same rows at the updated trial. Form compliance from the bulk
   solve. Continue each row's internal lambda AND omega from the previous Newton
   update, in its fixed tangent frame. New keys start at lambda=omega=0. Physical
   force is an output, not a replacement for these two internal variables.
5. Apply one Fischer–Burmeister normal Newton step with the radial Coulomb
   extension and ten Jacobi-preconditioned CR iterations. The radial extension
   is not the original FBA componentwise box-friction law. The returned physical
   force is dt²*omega*lambda; recover displacement using that SAME force.
6. Publish the direction through the original trial transition. Execute native
   dual bookkeeping, including DAT setup and penalty metadata. Replace full
   force and the corresponding existing episode rule only for keys that native
   publication actually contains. Do not insert cached rows into native history.
7. Run ordinary DAT acceptance and commit. Contact detection and DAT remain live;
   they are never replaced by the fixed row set used by this reference solve.

At the integration-step boundary clear the reference row cache and its internal
lambda/omega, matching FBA's default contact_warmstart=False. This does not clear
the native AL history: retirement, force transport, episode rules and penalty
updates remain unchanged. Reset recreates
the reference state. No late-stage cache clearing may depend on a fixed number
of outer iterations: lifecycle is owned by the integration boundary.

A row that separates has its updated positive gap evaluated by FB and can have
zero force. Retaining its definition within a step is not retention of native
zero-force contact curvature. Native zero-force curvature remains disabled.
No artificial displacement cap, deleted friction, material change, timestep
change or extra Newton/CR budget is part of the correction.

## Validation

- Check cold single- and coupled-contact steps against analytic linear systems;
  released/empty rows, force units and FP32 outputs.
- Verify that cached geometry stays fixed through actual native geometry changes;
  new intra-step contacts are admitted; force recovery includes admitted rows
  absent from current native slots; writeback contains only current native keys.
- Verify per-step row/state refresh, internal lambda/omega continuity within the
  step, reset, native penalty/normal metadata and graph guards.
- Run complete 200-frame sandwich trajectories including initial impact, 10ms,
  5 outer, CR10, original materials and DAT. Repeat independently.
- Audit entire trajectories: edge deformation, lateral motion, triangle/box
  intersection at frame ends, actual support, and early as well as late motion.
  Report raw trial/DAT corrections, not just late second-difference RMS.
- Reverse only the row retention by clearing the row cache each outer; confirm
  that the abnormal impact returns with the same new code and other settings.

A small Schur/bulk identity residual is not contact convergence. Discrete
triangle tests do not certify continuous collision-free trajectories. Historical
partial-step and AL-merit mismatch variants belong to diagnostic records, not
runtime branches. Broader backend/scene support is not implied by this experiment.

## Authorized linear-solver ablation (2026-11-02)

The user's new experiment changes only linear algebra. With fixed bulk B,
contact Jacobian J and FB weights U=diag(omega), the old Newton system is
S delta_lambda=b, where S=U J B^-1 J^T U+D. D includes the existing 1% diagonal
regularization exactly. The equivalent primal system is
(B+J^T U D^-1 U J) z=dt² J^T U D^-1 b,
with delta_lambda=D^-1(b-U J z/dt²). Use the actual native Vertex PCG kernel,
3x3 soft / 6x6 rigid block Jacobi preconditioner. The native PCG residual-forwarding option is retained for the requested
finite-budget comparison. Its history is reset at the integration boundary and
continued across outer iterations, matching Vertex. A budget of ten means one
RF projection plus nine Krylov iterations; cold PCG10 remains a diagnostic only,
not an equal-capability comparison with an exact bulk inverse.
No contact-law, history, force projection or DAT change is authorized here.

The user's subsequent restriction is one primal PCG per outer, with no auxiliary
bulk solves, contact-response RHS solves, or post-projection global solve.
The previous direct-preparation and auxiliary-PCG trajectory variants do not
satisfy this restriction and must not be presented as the requested replacement.

The user selected “严格只换线性求解器，先做同输入对照”. The immediate
comparison therefore freezes the existing coefficient preparation: the reference evaluates FB at a bulk-balanced gap and uses
 diag(J B^-1 J^T) in its coefficients. Removing these operations by evaluating
at current trial and using local block scales changes the Newton linearization,
not just its linear solver. Similarly, retaining a post-clamp equilibrium residual
instead of solving for a correction changes the inexact outer update. Such changes
must be explicit; no auxiliary solve may be hidden as setup or preconditioning.
All online experiments remain FP32; offline direct oracles are separate evidence.

### Primal Schur linear component

For already assembled linear coefficients, use the exact total-variable system

    B x - J^T U p = r
    U J x + D p = t

where p=dt² lambda_new and D is the existing positive local diagonal. Its primal
Schur equation is (B+J^T U D^-1 U J)x=r+J^T U D^-1 t. Invoke native Vertex PCG
exactly once and recover p=D^-1(t-U J x) locally. Empty rows still require only
the one bulk PCG. Do not project/recompute x within this linear component. Its
residual must equal the original coupled-system residual, including an inexact
PCG iterate; local elimination must not amplify it through another bulk solve.
Frozen-input direct/dual-Schur solves are offline oracles only. They are not
allowed inside this component. The surrounding nonlinear preparation and post-projection update are not
authorized to change. For the selected frozen-input comparison, also measure
both solver outputs through the identical original disk projection and recovery
as a separate offline diagnostic; do not call that diagnostic part of the
single-PCG component or claim an end-to-end inverse-free trajectory.

### Strict trajectory linear-solver intervention

After the same-input comparison, an isolated trajectory driver may replace the
CR update with the verified primal Schur component. Use the shared original
`fb_coefficients` calculation and the existing regularizer. Convert the locally
recovered total p to lambda, apply the identical disk projection, and feed the
projected force through the unchanged original response-based displacement
recovery. The original bulk factor/free step/response are retained and counted,
not replaced by extra PCGs or described as absent. The driver never executes CR.
Empty-contact outers use one native PCG on B,r instead of the existing free-step
output. Normal assembly, contact cache, target, history, DAT and commit stay
unchanged. Run the full original200-frame sandwich with PCG10 and record failure
if the trajectory fails; no parameter tuning or altered nonlinear update is
permitted to turn such a failure into success. This is not an inverse-free
production replacement or a performance benchmark.

### Offline finite-iteration linear recovery comparison

Under the authorized same-input linear-solver experiment, measure an additional
linear-algebra candidate without changing the nonlinear workflow. For the same
SPD dual linear equation S*d=b, use one native primal PCG to generate d by local
back-substitution, then compute alpha=(d^T*b)/(d^T*S*d). The returned correction
alpha*d minimizes the original linear quadratic along that direction. This is
an algebraic scalar minimization, not an extra Krylov solve or nonlinear merit
search. It must retain the same FB coefficients, RHS and regularizer; the exact
linear solution has alpha=1. Only an offline diagnostic is authorized here; it
is not a new default and does not claim inverse-free setup. All existing bulk
preparation and final friction projection/recovery remain explicit.

### Offline preconditioner diagnosis

The linear-solver-only experiment may compare FP32 block-Jacobi PCG with
FP32 IC(0)-preconditioned PCG on the same primal Schur equation. IC(0) retains
the matrix's existing nonzero lower-triangular pattern, without a diagonal
shift, fill or tuned drop tolerance; a nonpositive pivot is a recorded failure.
Exactly ten PCG iterations, one PCG call per outer; no RF in this diagnostic.
This CPU reference does not constitute a native-GPU replacement or a timing
claim. Existing bulk prep, projection and force-based recovery stay unchanged.

## Authorized terminal-clip ablation (2026-11-02)

User requests the proposed test: start from the verified stable complete coupled
reference; retain bulk preparation, FB/radial coefficients, one NSN/CR10, retained
rows/internal state, native bookkeeping, recovery and DAT. Only omit the terminal
`disk(lam, friction)` after the contact Newton increment. The unchanged disk
function clips tangent components to mu*max(lambda_n,0); it DOES NOT clamp
lambda_n. Do not introduce an additional normal clamp. Both paths recover primal
using their own actual returned force dt²*omega*lambda. Subsequent state therefore
continues the actual clipped/unclipped lambda respectively; do not restore a
clipped hidden history or mix forces from different trajectories.

Implement as an isolated diagnostic under results/fba-clip-ablation, no production
source/AOT changes. Both paths run200frames from frame1,10ms,5outer,CR10, with the
same complete-reference no-AL-search configuration. Repeat independently. At every
terminal projection observe raw lambda and a projected COPY, measure physical
force difference using the returned omega and dt², and verify returned force
matches actual selected lambda. Check identical call counts and matching
configuration. Report frame-end intersections, deformation, footprint, actual
motion/oscillation and any failure. An escaped cloth or failed run cannot be
reported as stable. Force units are N (existing reference convention), multiplier
units follow the reference dt² scaling. Comparison applies to the existing radial
friction FBA-derived reference, not automatically to official box-friction FBA.

## Authorized bulk-preconditioned primal PCG trajectory (2026-11-02)

User explicitly selected FBA primal Schur PCG: retain FB and primal recovery,
change only preconditioner to the exact current bulk inverse. Reuse the already
computed current-outer bulk Cholesky factor as M^-1; do not factor again or hide
these applications. Keep increment-form primal Schur coefficients, D including
original regularizer, local multiplier back-substitution, terminal disk and
response-based recovery identical to strict_trajectory.py. PCG budget10 means
original RF seed plus9Krylov updates, history reset at each integration frame.

Use an FP32 offline PCG implementation following the native RF recurrence, with
paired block-Jacobi and bulk-inverse arms sharing all code except the preconditioner.
This paired CPU control avoids attributing host/GPU reduction differences to the
preconditioner. Verify the block reference against native PCG on fixed inputs
before running trajectories. Do not claim bitwise native equivalence or GPU
performance. Count factor reuse and each bulk preconditioner application. Original
bulk preparation/recovery remain, as requested; no extra contact Newton or PCG.
Run original200frame sandwich and independent bulk repeat; report failures rather
than increasing iteration budget, changing geometry or choosing a new initial
point. The already measured complete FB/CR10 baseline remains the stable reference.

## Explicit bulk recovery after ordinary primal PCG (2026-11-02)

User requests ordinary primal PCG, recover dual, then apply bulk inverse once to
recover primal. Reuse the strict native GPU block-Jacobi RF/PCG10 substitution,
FB coefficients, dual back-substitution and terminal clip. At nonempty contact
outers replace response-form recovery free_step+response*force by one FP32
cho_solve(existing_factor, rhs+J.T*force). Same bulk, factor and actual clipped
force; no additional factorization or preconditioner change. Empty-contact outers
retain the existing strict driver's primal output. Record both recovery forms on
the SAME current input, return the explicitly solved one, and report their
absolute discrepancy and bulk residuals. The old response form is already
algebraically bulk inverse recovery; make that fact explicit.

Run matched native-PCG response-form and explicit-form trajectories (200frames or
actual failure), then repeat explicit form. Count the added recovery solves and
existing preparation separately. Do not conflate this with the preceding CPU
bulk-preconditioned PCG experiment. No algorithm tuning, extra Newton iteration,
new force law or production source/AOT change.

## Matched primal/dual Schur solution comparison (2026-11-02)

User now requests comparing primal and dual Schur solutions. On the same actual
stable complete-reference trajectory, intercept each contact core without altering
its output. Use exactly the same B,r,J,FB weights U,D (including existing1%
regularizer), old lambda and Newton RHS. Compare original FP32 CR10 with native
block-Jacobi RF/PCG10 and the already authorized FP32 bulk-preconditioned RF/PCG10.
Carry each PCG's own RF history within the common frame, reset at frame start.
No solver output may drive a different trajectory in this comparison.

Use separately permitted offline FP64 direct primal and dual solves as algebraic
oracles. Measure preclip primal displacement, physical dual force, primal and
contact residuals, no-clip bulk recovery, then identical terminal disk+recovery.
Report absolute mm/N and direct primal-dual agreement, not just relative residuals.
Check recovered_x-x=-B^-1*(B*x-r-J.T*U*p) before clip. This comparison is a
finite-linear-step diagnostic, not a reference implicit-Euler solution or proof
that a particular residual causes the full nonlinear vibration.

## Primal CR same-input ablation (2026-11-02)

User requests primal CR. Keep the existing frozen-input primal Schur matrix, RHS,
FB coefficients, local dual recovery and terminal clip/bulk recovery. Primary
CR arm uses the same 3/6 block Jacobi inverse and the SAME initial displacement
seed obtained from the native PCG's incoming RF history, then nine CR updates.
This is an RF-seeded CR, without PCG's subsequent RF direction deflation; do not
claim identical RF recurrences. A separate diagonal-Jacobi cold CR10 arm uses
the original dual CR recurrence and gates exactly, to compare the same Krylov
method on opposite Schur eliminations. All iterative calculations FP32. Retain
200 common reference frames, offline direct oracles and residual/recovery metrics.
No production change or new preconditioner search is authorized.

## No final primal recovery trajectory (2026-11-02)
User requests vibration after omitting final bulk recovery. Use the existing
native primal RF/PCG10, same FB preparation, incremental primal Schur, local dual
back-substitution and disk projection. Publish the TOTAL primal displacement:
free_step + response*(dt²*new_omega*old_lambda) + primal_increment. Do not mistake
the Newton increment for total displacement. For empty rows publish the primal
bulk PCG result. Keep clipped forces/internal states and all other outer/DAT
operations. Existing bulk factor/free response preparation remains explicit.
No extra projection, line search, altered history, iteration tuning or production
changes. Compare 200-frame trajectories and actual failures with recovery control;
repeat no-recovery. Report vibration AND deformation/support, with video.

## No-recovery first-divergence diagnostics (2026-11-02)
Authorized by user's request to inspect severe primal motion. Instrument the
existing no-recovery trajectory; capture frame/outer, total/base/increment
displacements, original local dual and clipped forces. On identical inputs
compute original dual CR and direct primal as OFFLINE shadow comparisons.
An isolated direct-primal substitution may test whether the same workflow
remains abnormal without finite Krylov error. Keep all other physics/DAT/FB
settings unchanged; no tuning or production adoption.

The diagnostic may additionally re-express the SAME primal equation in total
displacement variables (no bulk-balanced additive base): K*x=r+A.T D^-1 t,
t=h-U*gap+D*(dt²*old_lambda). Local total multiplier p=D^-1(t-A*x).
Use native RF/PCG10 with unchanged resets, FB, clip and no final recovery.
This tests the effect of increment initialization/cancellation at finite budget;
it is algebraically equivalent at exact convergence, not an assertion of equal
finite iterates. No production adoption.

## Authorized inverse-free primal contact path (2026-11-02)
User: primal Schur must use the contact diagonal inverse, no bulk inverse; “改”.
Implement the primal linear component and reusable state-local FB preparation in
the opt-in experimental source. Preserve the dual reference for comparison.
Shared contact-row ownership, material assembly, history, clip and DAT remain.
Primal evaluates the existing FB/radial coefficient law at current trial gap.
The existing contact scaling formerly used diag(J B^-1 J.T); its local replacement
is diag(J diag(B)^-1 J.T). This is explicitly a local scaling approximation, not
the exact bulk compliance or an unchanged numerical linearization. No global
B factorization, free step, response/compliance matrix or final recovery is allowed
on the primal path, including empty-contact outers. Existing FB1% diagonal
regularization uses the same local scale. No penalty/iteration tuning.
Assemble total displacement equation with A=UJ, positive contact diagonal D,
t=h-U*gap+D*(dt²*oldlambda), solve (B+A.T D^-1 A)x=r+A.T D^-1 t with one native
RF/PCG10 and locally recover p=D^-1(t-A*x), lambda=p/dt², original disk projection,
physical force=U*p after projection. This retains the existing radial/chart law;
it is not a new exact-Jacobian claim for Coulomb friction. Use FP32.
Confirm full coupled-system equivalence on identical frozen coefficients with an
offline oracle. Hard-fail if the trajectory calls a global direct bulk solve.
Run200frame sandwich, repeat and audit deformation/contact/vibration, compare
to the already measured bulk-prepared total-primal and dual references. Keep
the ordinary AL production default unchanged; this is not GPU performance adoption.

## Migration into the native contact lifecycle (2026-11-02)
User asks how to transfer the stable inverse-free update into Vertex and make the
original path equally stable. First test the boundary between the local contact
law and the native lifecycle, without altering the production default. Preserve
materials, target, DAT, timestep, RF and the one-PCG budget. Factor row admission
out of the reference solely to allow a live-row experiment with the same bulk
extraction and primal solve. Live rows use the current native keys, supports,
normals and Jacobians each outer. Continue internal FB state for surviving keys;
transport the tangential state into the refreshed frame. Removed keys no longer
participate. A separate arm seeds new rows from native transported physical force
with omega=1 and lambda=force/dt²; it is explicitly a different initialization.

Compare the retained-row no-bulk reference, live rows, and live rows with native
force warmstart over 200 sandwich frames. Record actual displacement, contact and
deformation outcomes. Do not infer FB superiority over AL from changed lifecycle
alone. No global bulk inverse, extra PCG, penalty tuning, zero-force persistence
or new damping is authorized. Subsequent migration must publish local contact
matrix/RHS terms into existing BSR assembly and recover force from the same
direction; host dense assembly is only a reference and not production adoption.

The native-history migration additionally tests projection of the actual output
force (not only internal lambda): clamp negative normal force to zero and project
the tangent onto the Coulomb disk with that normal force. Update the internal
representation consistently wherever omega is nonzero. This is an explicit
finite-Newton-step admissibility projection, not a new penalty/damping or a bulk
recovery. Record its effect on motion and the force bounds; do not claim it
preserves the pre-projection linear equilibrium equation. Test with the installed
BSR layout/kernel/RF; transfer only contact increments, preserving aliased material
coefficients. Check matrix transfer error at FP32 rounding scale and reject
missing contact support with a material discrepancy. CPU transfer remains an
experimental oracle; full production migration requires local GPU row publication.

## Min-map versus FB and native AL (2026-11-02)
User requests replacing FB by min-map and checking whether a substantive difference
from AL remains. Isolate the normal complementarity function first: replace
phi(g,sF)=g+sF-hypot(g,sF) by min(g,sF), with s equal to the SAME local row scale.
Select the gap branch at equality. Its coefficients are w=1,c=0,h=0 on g<=sF,
and w=0,c=s,h=-sF otherwise. Preserve the existing 1% diagonal regularization,
radial friction coefficients, physical-force projection, live native force history,
BSR/RF/PCG10, DAT, target, timestep and five outers. No production adoption.
This explicitly tests normal min-map, NOT a new full Coulomb projection Jacobian.
Check the active normal Schur row against AL with rho=1/(.01*s):
F_new=F_old-rho*(g+Jdx) before terminal projection. Compare original native AL
coefficients on actual inputs, including its own penalty/branch/episode rules;
do not claim unchanged AL iteration merely because the complementarity roots agree.
Run complete 200-frame sandwich and independent min-map repeat. Report both motion
and contact/deformation checks; do not interpret a quiet failed/lost-contact run
as success. Keep all actual calculations FP32 and one native PCG per outer.

A matched follow-up uses the exact native AL normal force intercept and normal
curvature already published for these same live rows, while retaining the same
radial tangent, local force recovery/projection and lifecycle. It replaces only
the normal Schur row by curvature Hnn and RHS fn (w=1,D=1/Hnn,t=fn/Hnn for active
rows; w=0,t=0 otherwise). This is an AL-normal coefficient control, not the full
native AL nonlinear update. It measures whether the normal law alone explains
the difference; it does not tune native penalties or claim friction equivalence.

## Native normal coefficient decomposition (2026-11-02)
User authorizes the follow-up diagnosis. Reconstruct the native normal force and
curvature from current row state/geometry and compare them to published native
rows before attributing any discrepancy. Within the common radial-friction,
physical-projection, live-history, native BSR/RF/PCG and DAT workflow, start from
normal min-map and replace one ingredient at a time: projected-force branch,
native penalty, conditional offset gap, episode factor, or normal damping.
Use actual existing coefficients; no parameter search. Record inactive/zero-force
curvature and negative force intercepts explicitly. If an ingredient is exactly
unchanged on all observed inputs, report that scope instead of a redundant run.
Complete 200-frame trajectories for informative interventions and repeat decisive
results; retain all failed experiments. No production behavior change is authorized.

After the single-ingredient tests, reverse a measured effect in reconstructed
native normal rows: compare the full native formula, its continuous-offset-gap
version, and its existing local-scale-stiffness version. This keeps all other
native normal ingredients and the common experimental tangent/update workflow.
The continuous version uses g=offset-depth on both sides of depth=0. Native uses
g=-depth outside, offset-depth inside. Record this residual definition change;
it is not an unchanged AL problem or removal of the offset. Verify force limits
on both sides of depth=0 using actual positive offsets and old force. No new
smoothing, tolerance, tuned penalty or production adoption is authorized.
The final factorial arm combines both previously tested substitutions (continuous
gap and existing local-scale stiffness), still retaining AL's positive-force
branch and episode factor. This is explicitly a combined diagnostic, not a new
parameter choice. Repeat the decisive combined result. Force-jump diagnostics
must distinguish cloth-coupled rows from static rows and label boundary limits
as hypothetical same-input limits, not measured jumps along a trajectory.

## Full native AL stiffness ablation (2026-11-02)
User requests testing stiffness in the original AL workflow. Isolated host diagnostic,
no production adoption: native live rows, material/inertia, native PCG/RF10, five
outers, dt10ms, native trial/endpoint AL and DAT. No FB coefficients, multiplier
back-substitution, bulk inverse or primal recovery. Compare unchanged native,
normal-only rho=1/(.01*diag(Jn diag(B)^-1 Jn.T)), and the same rho replacing the
shared normal/tangent penalty. Immovable rows retain native stiffness.
Keep native conditional offset, Coulomb projection, episode and penalty-growth
formulas. Evaluate projected AL forces at the actual updated trial for endpoint
history, not at the linear prediction. Normal-only keeps original tangent penalty;
its Coulomb radius still follows the changed normal force. Shared-penalty changes
both penalties explicitly. Keep stiffness fixed within each outer, recompute next
outer. Primary comparison has line search disabled, matching the normal-details
experiment; do not mix this with the interpolated-search baseline. Validate host
native-law reconstruction against published GPU response and endpoint history.
Use the established audited BSR delta transfer; runtime timings are not production
performance. Run full200frames, repeat informative interventions, audit geometry
and motion and show actual-scale video. Retain failures and report limits.

## Tangent assembly × force update factorial ablation (2026-11-02)
User requests further ablation. Four full200frame runs plus informative repeats,
with common local-scale normal AL coefficient, 5outer/RF+9PCG/dt10ms, no search,
FP32, native geometry and DAT. Factor A: original AL tangent assembly versus the
previous radial tangent assembly. Factor B: nonlinear AL endpoint force projection
at actual updated trial versus local linear force f-H*Jdx followed by the same
physical unilateral/Coulomb projection. Factor A changes only matrix/RHS tangent
terms; Factor B changes force writeback only. The radial+AL-endpoint arm is an
intentional hybrid for attribution, not a consistent new nonlinear solver.
Keep native provisional AL penalty bookkeeping unchanged in ALL arms, as in the
successful prior radial+linear path; update episode from chosen output normal
force in all arms. No extra solves. Carry actual selected force into next outer.
This differs from the previous native-stiffness experiment's recomputed penalty
growth; report the boundary and require the radial+linear arm to reproduce its
quiet behavior before claiming attribution. Verify linear back-substitution
against its row equations and same-input changes, native endpoint reconstruction,
BSR publication and force bounds. Record actual force-update disagreement and
iteration counts. Preserve failures and audit motion/deformation/geometry.
Follow-up attribution under the same request: after the factorial comparison,
repeat AL-tangent/linear-update and additionally restore native normal stiffness
in that arm. This tests whether linear force recovery alone suffices without the
local-scale penalty change. Same budget/history/geometry; no tuning.
Further component split: with original AL tangent assembly and common local-scale
normal stiffness, replace only normal force update or only tangential force update
by its linear-row value. The other component uses native nonlinear endpoint AL.
Apply the SAME Coulomb disk once using the selected normal force and the selected
unprojected tangent; never reuse a tangent already clipped to a different normal
radius. This isolates components without changing assembly or metadata policy.
