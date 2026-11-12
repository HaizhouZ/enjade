# Minmap common force-increment proximity

## 2026-11-11 existing penalty wiring completion

User requests the existing Delassus penalty plus the existing saturated friction
fix. `shared-minmap-scale` keeps the native minmap normal formula unchanged and
uses its existing100/s_n penalty for the tangential predictor AND saturated
quadratic. No FB derivative is copied. Native AL/form0 and FB remain unchanged.
Like the existing shared diagnostic, form2 is dispatch transport only; the
candidate explicitly invokes the existing form1 response so assembly, recovery
and force-work line search all evaluate minmap. No new normal root, projection,
history, cap, decay, budget, solver or line-search setting is introduced.

Compare current FB and this candidate through the existing automatic four-scene
batch, disabled control and gated Franka. The existing098 shared-minmap-proximal
candidate is algebraically the existing AL projected response with k=100/s_n
and the existing saturated friction fix. Its name does not make it a new law;
reuse its actual evidence as AL-scale evidence, explicitly retaining its date
and provenance. Do not claim either candidate passed both scenes in advance.

2026-11-10 user authorizes fixing minmap mismatch first, then investigating FB.
Validate in an isolated current-source path before production adoption.

Keep normal minmap, physical force history, Coulomb disk, frozen saturated
tangent quadratic, recovery, target initialization and complete VT/EE unchanged.
For minmap w is0 or1 and c is s_n or0 respectively. Its added force-increment
regularizer is exactly rho=.01*(c+w*w*s_n)=.01*s_n in BOTH branches.
The old tangent predictor uses an unrelated history-dependent penalty k_t,
equivalent to rho_t=1/k_t. Replace only that input by k_t=1/rho=100/s_n.
Use the same transported physical force f0 as center in both components.
This choice inherits the existing normal regularizer and introduces no tuning.

Normal frozen equation remains w*J_n*dx+(c+rho)*df_n=phi.
With normal disk radius frozen at the existing assembled normal force, the
tangent proximal condition is 0 in g_t+J_t*dx+rho*(f_t_new-f_t0)+N_disk(f_t_new).
Thus its predictor is f_t0-g_t/rho and its disk projection and saturated
quadratic use that SAME coefficient. This does not claim the existing frozen
radius/majorization is the complete coupled Coulomb Jacobian. Saturation can
still produce different normal/tangent effective responses; do not equalize them.
Zero movable compliance yields zero penalty and no newly manufactured response.
FB and legacy AL remain untouched by this intervention.

Use current native AOT plus explicitly recorded affected-kernel JIT overrides;
disabled dispatch is native. Automatic baseline/disabled/matched comparison:
four existing flat/light, flat/heavy, crease, tilted sandwich fixtures,200frames,
5x10,target,no loaded decay. Verify disabled physical arrays bitwise. Require
finite complete trajectories and existing support-range checks before Franka
diagnosis (not physical acceptance). Then original/disabled/matched first grasp,
420frames, two repeats, same existing model/motion/budget and oblique videos.
Do not tune or conceal failed outcomes. Production adoption requires reported
physical results; do not infer successful grasp from a passed linear solve.

## Complete proximal minmap candidate after the coefficient-only comparison

087/088 retains the old regularized-Newton normal update. Separately test the
complete common-proximity subproblem: rho=.01*s_n, center=f0, normal condition
0<=fn_new perpendicular to g_n+rho*(fn_new-fn0)>=0. Its exact local solution
is Fn=max(0,fn0-g_n/rho), with Kn=1/rho when positive and0 otherwise.
The tangent uses the same rho and frozen disk radius mu*Fn, the same existing
saturated quadratic and physical recovery. This is the existing AL projected
normal/tangent evaluation with k=1/rho, i.e. minmap applied to the regularized
condition BEFORE choosing the branch. It is not the same iteration as adding
rho after linearizing the unregularized minmap. Compare both identities with
independent equations. No new coefficient or solver. Preserve087/088 as the
coefficient-only experiment; do not relabel it as the complete proximal map.
Run the same automatic sandwich-before-Franka diagnostic, native remains the
unchanged old minmap control. Production adoption remains pending its result.

## 2026-11-11 common-proximity scale and exact local root diagnostic

User authorizes investigation and repair across both scenes. Isolate a candidate
rho=s_n in both force components, compared to089 rho=.01*s_n, without modifying
production. This removes the factor100 in local gain; it is an explicit
intervention, NOT claimed to inherit FBA's exact parameter. The coefficient1
uses the contact-free diagonal compliance as its unmodified unit scale.

For each frozen local position and physical history, solve
0<=fn perpendicular g_n+rho*(fn-fn0)>=0 exactly. Then solve the fixed-radius
Coulomb tangential proximal inclusion exactly by disk projection. The normal
FB equation for these same regularized arguments has precisely the same local
root as minmap, including the inactive branch. The tangent radial FB condition
on regularized slip also has the same sticking/sliding disk root. This is a
change from one frozen radial-FB iteration to local root elimination, not a
claim that production's original frozen updates were algebraically equivalent.
Keep the existing saturated symmetric quadratic and global primalPCG, full
contacts, physical histories and budgets. No new cap/decay or dense solve.
Check independent normalFB/minmap zeros and tangent Coulomb inclusion; then
run the same automatic four sandwiches and first-grasp diagnosis. Report both
scenes and do not adopt a candidate solely on algebraic identities.

## FB local friction elimination diagnostic

Keep normal FB and its symmetric primal elimination. First isolate tangential
local solution: at the outer linearization, use the normal affine force F_n to
set R=mu*max(F_n,0). Solve the tangential Coulomb/FB condition with increment
proximity rho=.01*s_n exactly: F_t=projection_disk(R)(f_t0-g_t/rho).
Equivalence is to the radial FB condition on REGULARIZED tangential slip
z_t=g_t+rho*(F_t-f_t0); it is not a claim that the old frozen-e equation equals
this update. At interior |F_t|<R, z_t=0; on boundary F_t opposes z_t.
Retain the existing saturated quadratic K_t=(1/rho)*min(1,R/|predictor|).
This is a symmetric majorization, not the full nonassociated Jacobian. No
normal derivative is copied. The physical Coulomb law, histories and solver
are unchanged. Record this explicit nonlinear-update intervention.

A second variant also places the SAME proximity inside the normal FB gap:
Phi(g_n+rho*(f_n-f_n0),s_n*f_n). At f=f0 its force derivative is
-(c+w*rho), so F_n=f_n0+phi/(c+w*rho), K_n=w/(c+w*rho).
This variant is one Newton normal linearization and exact local tangential
elimination, not an exact local solve of normal FB. It keeps signed normal
intercepts for primal assembly and existing final force projection. Compare
against the first variant to separate this denominator change. Both use the
existing static scale .01*s_n, no new tuning/cap/decay. Candidate names
fb-tangent-proximal and fb-common-proximal; current FB is their disabled control.
Both are isolated diagnoses pending combined physical verification.

## Retain original FB radius evaluation point

The fb-history-proximal diagnostic retains original FB's frozen normal-history
radius R=mu*max(fn0,0), while replacing only its frozen-e tangent update by the
exact local disk/FB proximal root with rho=.01*s_n. Normal F/K are unchanged.
Unlike093, radius is not taken from a signed normal affine intercept: that
intercept is not the normal force resulting from the coupled solve. This
retains the original block's lagged radius convention without zeroing history.
Final recovery still projects against the actual recovered normal force.
The component oracle uses this exact declared radius; this is not full coupled
Coulomb linearization and is not called production acceptance until tested.

## Exact local proximal root and disk differential

The minmap-exact-proximal diagnostic retains089's exact local Fn,Ft and
rho=.01*s_n, changing ONLY the saturated tangent quadratic to the derivative
of the frozen-radius disk projection: Kt=k*(I-u*u^T) times R/|predictor|
outside the disk, k*I inside, zero for zero radius. The normal block is unchanged;
the normal-radius cross derivative is still frozen, explicitly not a full
nonassociated Jacobian. This block is symmetric PSD and uses existing PCG.
Independent finite differences away from the switching boundary must match.

Both normal and tangential FB residuals on the same regularized local arguments
have this same closed-form root; component checks must verify those roots and
identical evaluated F/H for form1 and form2. This is exact local elimination,
not current production's one frozen radial-FB update or copied derivatives.
Compare against089 for the matrix-only intervention; current-native disabled
controls remain part of the automatic run. No production adoption on incomplete
or transient-lift evidence.

## Joint cone differential diagnostic (097)

The user's joint repair request authorizes an isolated coupled candidate, not
adoption. Keep rho=.01*s_n and physical center f0. Let z=(g_n,g_t) in physical
contact coordinates and zhat=(g_n+mu*|g_t|,g_t). Evaluate F=Proj_K(f0-zhat/rho),
K={f_n>=0,|f_t|<=mu*f_n}. The de Saxce correction is necessary: at a fixed
point this is Signorini plus nonassociated Coulomb, not associated dilation.
Source: Siconos friction-contact problem formulation,
https://nonsmooth.gricad-pages.univ-grenoble-alpes.fr/siconos/users_guide/problems_and_solvers/friction_contact.html .

Freeze only the scalar correction mu*|g_t| during the symmetric inner step;
H=(1/rho)*DProj_K is a complete coupled cone-projection differential, symmetric
PSD. This is NOT the full derivative of the corrected nonassociated residual.
At the cone boundary its normal/tangential cross terms ensure the linear force
increment lies along the cone tangent. Keep existing final physical projection,
DAT, histories, full contacts and5x10PCG. No additional solver or parameter.
This candidate is named minmap-cone-proximal, not FB. Root identity, projection
finite differences, symmetry/PSD, cone tangent and nonassociated slip roots
must pass before the automatic four-surface gate and conditional Franka run.
At finite rho its subproblem is modified by the frozen correction; only fixed
points are claimed to satisfy original Coulomb. Report this approximation and
all failed results. Production stays unchanged until joint physical acceptance.

## Candidate force-work routing correction

The current minmap line-search implementation evaluates normal_complementarity
and tangent penalty inline; overriding projected_force alone does NOT replace
its merit. Sandwich fixtures have linesearch=False, so their data is unaffected.
Franka089/092 used this mixed candidate/old merit: retain trajectories but do
not attribute successful grasp to the candidate contact law alone.

The shared-minmap-proximal and shared-cone-proximal test selectors use native
form2 solely as dispatch transport, because form2 evaluates force-work through
projected_force for both mesh and planes. Candidate macros replace the complete
normal/tangent law for all nonzero forms; actual law is named explicitly in
provenance. Controls remain current physical FB, not AL. No production source
or AOT is edited. All other uses of form1 versus2 outside response and merit
must be checked; current scheduling/history only distinguish zero/nonzero.
Component probes must cover the form2 candidate dispatch. Use fresh runs and
do not call this mathematically equivalent to mixed-merit089. Future production
adoption should unify the merit API rather than retain diagnostic dispatch.

## Fixed 2x2 completion: cone coupling versus scale

Complete the existing factorial (separate disk/common cone) x (gain100/s_n,
1/s_n) with `shared-unit-cone-proximal`. This fourth cell changes only the cone
candidate's common gain to1/s_n, the same unit scale already tested in092.
No tuning between scenes. Both cone cells use the complete PSD cone differential
and frozen nonassociated correction. Independent CPU/GPU/root checks apply at
both scales. Form2 dispatch ensures the merit uses the same candidate force.
This is still an isolated candidate, not accepted on algebra or initial lift.

## Consistent force-work globalization diagnostic (100)

Actual sandwich plans have linesearch=False; Franka has linesearch=True. After
fixing the candidate merit dispatch, test `shared-minmap-linesearch` with exactly
the098 local normal/disk rule, full contacts, retained histories, target and5x10.
Enable existing native force-work line search ONLY for sandwich intervention=on;
controls and disabled keep their original linesearch=False. This is an explicit
algorithm intervention compared to098, not a changed baseline or extra budget.
Franka already uses that same line search, so no extra Franka setting changes.
Document actual settings per-run and repeat all four surfaces automatically.
Do not claim success unless motion and support pass; do not equate convergence
of the work quadrature to physical acceptance. No custom cap or displacement
rule. Existing solver's unsupported contact-area/line-search boundary remains.

## State-matched continuation diagnostic (2026-11-11)

User requests analysis of two failure modes and authorizes same-state continued
updates. No production adoption. The fixed3x3 matrix uses prefix/destination
laws: current physical FB, existing098 shared-minmap-proximal, existing102
shared-minmap-scale. All contact response/merit kernels switch together only
at a timestep boundary; no parameter, force-history conversion, cap, decay,
solver, budget or contact-coverage change. Sandwich10kg switches AFTER frame10,
Franka AFTER frame120, based on saved onset evidence; continue original200/420
frames. This is a continuation diagnostic, not independent physical acceptance.

Each destination repeats exactly the same prefix. Queue boundary copies of
positions, velocities, integration storage, rigid state, plane history, contact
history/IDs/epochs and PCG forwarding history; export only after simulation.
Require matching boundary-state hashes and prefix q/body trajectories against
the corresponding stay-on-law control. Never substitute matching positions
alone for equal physical and force history. If a relevant state/prefix differs,
retain the run and exclude that pair from same-state causal conclusions.
A disabled schedule wrapper must match unchanged currentFB native execution.
Existing historical diagonal runs are checked as source/AOT-compatible
references, never silently overwritten. No AL baseline reruns.

Queue actual per-outer motion/force observations around the boundary; retain
original complete contact detection and geometry refresh thereafter. Analyze
both immediate increments and subsequent motion, not only final outcome or
linear residual. Source states from all three laws separate state dependence
from destination-law effects. Run sandwich matrix first; Franka is explicitly
requested as the second diagnostic even if some sandwich cells vibrate.

State continuation checkpoint refinement: repeated identical physical prefixes
can have different contact-slot allocations. Therefore save all GPU tensor
storage owned by Simulation recursively (including broadphase/row ordering and
PCG/body scratch caches), and restore the authoritative stay-on-law boundary
checkpoint before destination execution. The nativeFB no-op wrapper restores
the unchanged native checkpoint, testing identity continuation. Verify every
restored buffer hash, plus prefix motion; do not merely canonicalize rows and
claim exact state. No numerical value or force is zeroed/recomputed by restore.

After full checkpoint restoration, the causal start is the restored boundary,
not the preceding independent replay. Require all restored GPU buffers/time
bitwise equal; separately retain any earlier prefix differences. This is an
explicit restore experiment, not a claim that independent runs were identical.
Supplement sustained switches with the same3x3 one-timestep pulse: switch only
frame11 /121, then resume prefix law from the resulting state without another
restore. This distinguishes sustained forcing from a persistent effect of a
one-frame update difference. Complete unchanged diagonal/native controls may
be reused with output hashes and unchanged numerical source/AOT; record harness
changes explicitly. No state difference is waived at the actual causal start.

Confirm the observed102→FB one-frame pulse first-grasp change with a fixed
2×2 identity/pulse × repeat1/2 batch. All four restore the exact saved102
frame120 GPU state; identity remains102 at every frame, pulse usesFB only121.
No parameter/history change, full420frames5x10, both fingers observed. Require
exact restored state, retain both repeated trajectories and force/motion evidence.

## 2026-11-11 single-outer localization

User requests localization of the demonstrated one-timestep change. Use the
same authoritative102 frame120 checkpoint and unchanged420frame budget.
Automatic fixed jobs: identity, all five outers FB at121, and only outer1/2/3/4/5
FB at121. Before each prepare_outer select the complete existing law, retaining
it through assembly, merit, recovery and acceptance. All other frames/outers
remain102. No partial-matrix replacement, history mutation or parameter tuning.
Require exact restored state plus identity and full-pulse trajectories matching
106 controls before interpreting five single-outer interventions. Queue existing
motion/force data onGPU, analyze after execution. This is continued Franka
causal diagnosis explicitly requested after105 sandwich/Franka matrices, not
Franka acceptance or a production candidate. More precise mechanism needs actual
coupled steps and contact states, not only endpoint height.

## Pure softening negative-control diagnostic

User says a successful pulse is not meaningful if it only weakens response.
Add a fixed diagnostic retaining102's minmap branch and AL tangential disk rule,
with stronger increment proximity only. Derive the single factor52.5 from the
existing FB new loaded contact: fn0=0, gap<0 gives w=2,c=s,d=1.05s and
Kn=2/(1.05s);102 active Kn=100/s, hence ratio52.5. This is a fixed analytic
comparison, not fitted to trajectory outcome or copied FB derivatives.

Normal-only: retain minmap phi,w,c and physical center fn0; multiply its frozen
denominator d by52.5. Equivalently add positive51.5*d to the force-increment
regularizer; F'=fn0+(F-fn0)/52.5, K'=K/52.5. Do not damp total history force.
Tangential-only: replace predictor penalty100/s_n by100/(52.5*s_n) and apply
that same penalty to existing saturation quadratic. Radius still derives from
the chosen normal intercept; Coulomb mu, final recovery and history unchanged.
Both changes together is the third control. Because the normal intercept sets
the disk radius, actual saturated tangent curvature need not decrease on every
row; distinguish input proximity from the final coupled response.

Automatic frame121 outer1 normal-only/tangent-only/both plus whole-frame both,
identity and originalFB outer1 controls, all from the same checkpoint. Validate
GPU F/H against independent frozen minmap+disk equations. This is not an adopted
softening scheme or proof against every conceivable softening. If this alone
reproduces grasp, label the earlier pulse evidence insufficient for a new fix.

Pure-softening implementation control: preserve native predictor arithmetic order,
not an equivalent recentering/subtraction implementation. Include a no-softening
version of the SAME macro for all five outers at121 and require its complete
post-restore q/poses/trial/anchor/alpha to match102. Do not interpret candidates
until that control passes. Retain108 as the initial implementation record;109
is the refinement including this additional disabled arithmetic control.

The pure-minmap softening experiment's required disabled controls are identity102
and the same macro with softening disabled. Additional independent FB repeats
are reference evidence, not a prerequisite for testing a minmap-only intervention.
Preserve a failed FB repeat check separately; do not weaken the required full
minmap-control equality. Final pure-softening batch contains those two controls
and the four declared normal/tangent/both interventions, without an FB rerun.

## Frame-end velocity cross-ablation (user request 2026-11-11)

Replay110 normal-outer1 and both-outer1 from their exact120 checkpoint,
queue fullGPU state after COMMIT121, and require full post120 trajectories
and accepted alpha to match110. Then run a fixed2x2 from these121 states:
receiving full state normal/both × donor velocity normal/both. Copy only
physical per-vertex velocity and affine-body12-component velocity, including
their public/batched storage views. Preserve receiver positions, contact force
history, slots, integration/PCG scratch, controller and time. Do not zero
velocities or rewrite old_q/positions to manufacture velocity consistency.
This explicit velocity impulse is a causal diagnostic, not a physical method.

Preload boundary states before timing; onlyGPU copies at intervention. Queue
post-intervention state and check every nonvelocity buffer matches receiver
and every velocity view matches donor. Same-donor controls must match the full
receiver trajectory after121. All runs retain420frames5x10,target,fullVT/EE,
currentAOT,no cap/decay. The user explicitly requests this Franka diagnosis;
no additional AL or sandwich acceptance runs. Report all four cells and whether
outcomes follow velocities, remaining state, or interaction. Never infer velocity
alone is the original numerical error merely from a change in outcome.

## Contact-patch relative-velocity components (2026-11-11 diagnostic)

User authorizes separate normal/tangent velocity exchange after111. Reuse verified
111 full end121 receiver states. Freeze the patch and local directions from the
COMMON frame120 outer5 finger-cloth rows. Include all cloth vertices with nonzero
feature weight. For each vertex use its strongest absolute-weight row (stable
row-index tie break), unit recorded contact normal n and the row's normalized
absolute rigid vertex weights to interpolate the finger velocity. This chooses
one local contact direction for multiply incident vertices; report that convention.
The same frame and point interpolation apply to both donor/receiver; no force
weights, runtime contact deletion, tuning, or inferred final normals.

Let u=v_cloth-v_finger, delta=u_donor-u_receiver. Set only patch cloth velocity
v'=v_receiver+P delta, where P=nn^T, I-nn^T, or I. Copy both physical vertex
velocity views consistently; retain ALL rigid velocities and all other vertex
velocities, positions, history, scratch and time from receiver. Self donor uses
exact original arrays without arithmetic. Assert projector identities, disjoint
component sum, alias equality, selected-component replacement and orthogonal
component retention within float32 rounding. Store prepared velocities/hashes
before runs and verify every post-intervention GPU buffer. This is an imposed
velocity impulse, not a proposed physical method or attribution to a force.

Fixed eight jobs: two self controls, then normal/tangent/all for each receiver
with the opposite donor. Controls must match full111 receiver trajectories.
All candidates start from verified existing121 state, not an independently evolved
state; all retain420frames5x10,target/fullVT-EE/currentAOT. User explicitly
requests this Franka diagnosis. No AL/new sandwich runs or production change.
Report actual relative patch motion and lift/retention; a velocity component
changing outcome does not by itself identify the force that created it.
