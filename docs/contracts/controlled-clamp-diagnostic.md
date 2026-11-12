# Controlled clamp diagnostic (experiment only)

User authorizes a small clamp example with a known no-slip motion, following127.
Do not change production contact, solver, AOT, history, or iteration budgets.

Use a horizontal free cloth patch fully covered by two mesh platens. The lower
platen is static in a translating fixture frame; the upper has known mass and a
free vertical prismatic joint to the lower. Gravity provides the normal load;
no normal position drive. After a fixed settling interval, apply the uniform
inertial acceleration corresponding to smooth fixture translation, then hold.
Check actual platen motion and normal settling; nominal weight alone does not
certify established support.
Retain complete VT/EE and cloth half-thickness. No ground plane or robot.

For a settled flat sandwich, N_upper=M*g and N_lower=(M+m)*g. A sticking
translation requires total tangent force m*a, below mu*(2*M+m)*g. This aggregate
bound is necessary, not sufficient for local sticking under arbitrary pressure
distribution. Report the flat full-coverage premise, measured support and
deformation. Failure of the premise invalidates a claim of friction-only error.
No springs are used as a physical friction reference.

Fixed batch: native physical FB; identical disabled adapter; existing shared
minmap-scale; zero-friction FB negative control. Target initial guess, dt1/120,
5outer x10PCG, RF, line search, retained physical history, no cap/decay. Native
and disabled complete trajectories must match before interpreting candidates.
Each child is a fresh process/output with source/model/AOT hashes. Queue all
observations onGPU and export after stepping. No manual parameter tuning.

Measure same-material motion relative to actual lower/upper surfaces, relative
velocity, platen target error, cloth shape and upper vertical motion/support.
Use fixed pre-motion reference and full time curves. Report raw absolute
quantities, plus frictionless negative control. A pass in this simple example
does not explain or fix Franka; a failed preload is a distinct result. Automatic
page, plots and synchronized motion video. No production adoption.

Use the existing joint DAT with a static lower platen in a translating frame.
Do not disable or replace joint DAT. Precompute requested
translation X_k, V_k=(X_k-X_{k-1})/dt and A_k=(V_k-V_{k-1})/dt. Apply uniform
inertial acceleration -A_k to every mass via the existing gravity input (plus
vertical gravity). This preserves BE kinematics under a translating frame.
The no-slip reference is now constant material coordinates in the clamp frame.
Add X_k only for explicitly labeled inertial-frame plots, never to simulation
state. Upper lateral guide errors and normal settling remain checked.

The first light-transport case130 demands only1/2531 of nominal friction capacity.
Complete the same fixed fixture with extra uniform opposing cloth traction at
25%,80%,120% of mu*(2M+m)*g. Twenty frames smooth loading,80 hold,20 unloading
inside the existing motion interval. No material/contact or solver changes.
Include native/disabled and frictionless controls again. Above-capacity failure
is expected, not a bug; below-total-capacity alone does not guarantee local stick
under nonuniform pressure. Record actual load, coverage loss and early response.

## Rigid-sheet comparison (explicit user request)
Replace soft DOFs by one free ABD rigid sheet, retaining the exact49 midsurface
vertices and triangle list,0.5mm collision half-thickness, total mass and initial
pose. Use the lumped sheet inertia, plus the1mm thickness contribution to its
in-plane rotational moments. No contact feature deletion or lower-resolution box.
The existing jointDAT cannot handle the additional free body outside its tree.
Use joint_dat=False (ordinaryDAT) for BOTH rigid and newly rerun cloth fixtures;
keep affine rigid formulation, dynamical joint constraints, fullcontacts,
5x10,line-search,physical histories and AOT unchanged. Verify native/disabled
controls separately; compare old131cloth only with the DAT change disclosed.
Use existing FB and shared-minmap-scale at fixed25/80/120% nominal capacity;
include a zero-load FB control and rigid frictionless negative control.
Apply the same total external traction as a center force to the rigid sheet,
and as mass-distributed vertex forces to cloth, with zero net initial torque.
Save force commands, mass, geometry/pose/thickness checks and effective settings.
Report actual translation/rotation/deformation and support, plus loss of coverage;
a free rigid sheet must not receive an artificial guide or prescribed motion.

## Same-state convergence diagnostic (user authorized)
User explicitly authorizes increasing only outer iteration budget to distinguish
finite-budget slip from a model error. This is not a production budget change.
Replay rigid FB and existing minmap at80% nominal load with unchanged5x10
baseline. Queue complete GPU states immediately before loaded frames121 and140.
For each state restore every buffer and time, retaining applied command and
history, and solve ONLY that timestep at5/20/80/320/1280outer with10PCG fixed.
Do not advance physical time repeatedly or feed refined states into a rollout.
Require5outer identity with baseline and baseline identity with133. Record
actual same-material motion relative to both platens, velocity and coverage.
Frame140 already inherits sliding velocity: nonzero converged velocity alone
cannot prove incorrect friction. Neither force nor linear residual certifies
physical acceptance. Export queued observations after solves.

## Same-state law comparison (diagnosis only)
To explain134, replay both original133 rigid80% trajectories unchanged, then
restore each complete frame140 input and independently solve with nativeFB or
existing shared-minmap-scale for80outer/10PCG. Same-law first5 and final80
must reproduce134; full baseline must reproduce133. Use the existing dynamic
law dispatcher, preserve histories/commands/time, and record every restored
buffer. Queue actual contact inputs, normal/tangent compliance, history,
assembled force/curvature, recovery and accepted motion at declared outers.
No copying derivatives across components, no new constitutive law or defaults.
Compare convergence within one common starting state before interpreting
cross-trajectory speed differences. Read actual coupled motion alongside local
coefficients; a coefficient ratio alone is not causal evidence.

For causal attribution after the same-state comparison, use a fixed2x2 of
existing normal and tangent update blocks: FB/FB, minmap/projected tangent,
FB/projected tangent (existing fb-tangent-proximal), and minmap/FB tangent.
Replace each whole local force/curvature block together, consistently in
assembly/recovery/search. The projected tangent uses its existing100/sn scale
and selected normal predictor. Do not copy a derivative alone or change the
Coulomb coefficient. Verify hybrid first-outer normal/tangent blocks against
the full-law same-input formulas; hybrids are diagnostic only, not production.

## Low common scale (user-requested toy test, experiment only)
Keep the current minmap residual phi=-min(g,sn*fn), branch w=1[g<=sn*fn]
and c=sn*(1-w). Compare existing d=c+.01sn, tangent penalty100/sn with
low d=c+sn, tangent penalty1/sn. Thus active Kn changes100/sn to1/sn;
inactive normal force relaxation changes consistently as well. This is NOT
old unit-proximal form0, and not a tangent-only parameter change. Preserve
physical history, projection, full contact coverage, current AOT, target,
ordinaryDAT,5x10 and300frames. All assembly/recovery/search use the same
isolated response. No production adoption. Before runs independently verify
GPU force/curvature against the formulas including both branches/saturation.
Automatically compare rigid/cloth at25/80% loads with both scales and fresh
nativeFB/disabled80% controls per model. Check full control trajectories,
identical model/load/settings per model, and output/source hashes. Report
actual relative material motion, first coverage loss, preload and videos.

## Full-rollout outer convergence follow-up, 2026-11-12
During user-authorized slip repair after159, retain nativeFBnormal/tangent,
all physical histories, parameters and current geometry lifecycle. Compare
5/20/80outer per timestep for the complete300frame rigid/cloth25/80%clamp,
PCG10 fixed. This extends the authorized same-state convergence diagnostic
to test whether building force promptly throughout loading prevents cumulative
slip. Native/disabled5outer80%controls permodel must be bitwise equal, and
all5outer rollouts must match current160native controls. No controller,
regularizer,contactlaw or production budget changes. Queued observations and
source/currentAOT/initialstates/settings verification; full report/video and
coverage gates. A successful rollout is not a proof of timestep convergence
or a resolved Franka grasp; production acceptance remains separate.

## Increased clamp pressure, 2026-11-12
User requests pressure increase after horizontal force audit163. Compare existing
rigid minmap high and low scales at nominal top normal load1x,2x,4x. Increase
only a constant external downward force on top body1, from frame1; leave its
mass/inertia and specimen mass unchanged. Extra force=-(factor-1)*.001*9.81 N.
Keep the original absolute horizontal traction (peak.00841305596 N), gravity,
reference-frame acceleration, geometry, friction, algorithm, force history,
120 settling frames and300frame5x10 run unchanged. Do not recompute horizontal
traction from the increased capacity. Record the exact applied upper force.
The factor1 disabled path must match163's corresponding observed control
trajectory before any higher-pressure run. No restoring historic AOT.
Queue the existing horizontal force observer and compare actual top preload,
relative displacement/velocity, loss of coverage, force-motion residual and
measured friction capacity. Report insufficient settling or nonmonotone effects
without hiding them. Fresh automatic report/video; no production changes.
