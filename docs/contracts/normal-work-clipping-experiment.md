# Normal-work displacement clipping — isolated research

2026-11-05: user authorizes research of DAT-like direct displacement restriction
using non-positive normal work over a physical timestep. This is not approved
for production. Preserve native stiffness, histories, target initialization,
full VT/EE, timestep, 5×10, RF and explicitly selected native line search.
Proofs and counterexamples are in `../math/normal-work-clipping-experiment.md`.

First audit native trajectories, without modifying any algorithm buffer. Freeze
each current row's normal and material-point weights for a single observation.
Use those same points at the physical step's beginning and candidate endpoint;
do not substitute the contact's persistent tangential reference or the previous
outer's trial. Pair work uses relative motion, including motion of both bodies.
Individual-body normal work is not pair work for moving supports.

Let u=n·(r_candidate-r_start), f_A be the assembled normal force, and f_B the
nonnegative normal component of frozen linear recovery at the candidate. Record
f_B*u (backward-Euler endpoint work), f_A*u (frozen force sample), and the work
of the positive-part frozen normal affine law along the start-to-candidate
segment. These are distinct diagnostics, not three interchangeable energy laws.
The normal affine interpolation uses the actual frozen normal curvature and
current trial reference; tangential/normal coupling and changing geometry must
be disclosed. Repeat at DAT's actual accepted anchor with the same row/force to
measure the trial/anchor distinction; that pair is not automatically a solved
physical state. Never sum outer diagnostic work as physical timestep work.

For a scalar frozen law f(u)=max(0,a-ku), k>0, endpoint non-positive work allows
u≤0 or f(u)=0. With a>0 the prohibited interval is 0<u<a/k: large separation
beyond a/k passes despite positive work along the intervening loaded segment.
This algebraic distinction is not by itself a defect of endpoint work: the
positive-part affine path is not necessarily the physical force history.
Conversely using a positive frozen force forbids all positive u and may inhibit
legitimate unloading. Mathematical checks must cover this distinction, inertial
trial repair, common motion, moving supports and shared-DOF contacts.

For implicit Euler, the primary proposed diagnostic is endpoint pair work
W_n = lambda_end * n·(r_end-r_start) = P_end * U_end under the corresponding
frozen linear kinematics, P_end=h*lambda_end. Do not replace this by midpoint
impulse work from a different integrator or by the integral above. If the
discrete momentum equation has residual r, multiplication by the full step
displacement introduces r·(q_end-q_start) in the energy balance. Thus W_n≤0
alone does not certify the full AL/PCG/DAT step: bulk linearization and the
trial/anchor mismatch remain possible energy terms. Endpoint-zero-force rows
are not automatically erroneous merely because the affine-path integral is
positive. They require an actual balance/trajectory check, not automatic locking.

Diagnostic execution uses the existing native controls entry point with a named
flag, current AOT, GPU-only queued observations and fresh output. Native/disabled
and observed/unobserved trajectory equality are required before interpreting
observations. No clipping is installed by the diagnostic flag. A future clipping
intervention must state force sampling, activation, separation, propagation and
consistent force-recovery rules before being run. No fixed active-set freeze,
independent body-proxy corrections, global force cap or softened material.

## First direct-displacement intervention

Run after native line search, before native frozen force recovery. Let d be the
current generalized PCG increment, u_i(d)=n_i·(r_trial-r_start+J_i d), and
f_i(d)=max(0,n_i·(f_A-H_i J_i d)). For a row with both u_i>0 and f_i>0,
project d toward the halfspace u_i≤0 using the physical inverse mass/inertia
metric: d <- d - M^-1 a_i*u_i/(a_i^T M^-1 a_i), a_i=J_i^T n_i.
Rows with f_i=0 may separate; activation is reevaluated every projection pass.
This does not project force to zero and does not reduce the contact stiffness.

Shared generalized columns are combined before computing a row denominator.
Parallel corrections are relaxed by the reciprocal maximum incidence degree
among that row's movable columns and summed into the shared direction. Use a
fixed, explicitly reported projection budget (separate from the unchanged
5×10 solver budget). Finite passes are NOT asserted feasible: record remaining
positive work and maximum loaded separation before/after and after actual DAT.
This first implementation supports the native 6D mesh sandwich and static
planes; finite rotation differs from its frozen J and is measured separately.
No claim of DAT's every-pass guarantee or general articulated support is made.

The physical start is sampled before each timestep. Only d and its existing
soft-result view are changed. Native force recovery then consumes the modified
d; RF history, targets, initial trial, stiffness, contact state and DAT are not
rewritten. The correction alters the accepted direction after line search, so
the earlier Armijo acceptance is not a certificate for the corrected step.
Disabled intervention must be bitwise neutral. Compare original search on
against the same configuration with direct clipping; no current-position seed.

## Nearest admissible branch comparison

The endpoint-work condition is a union: u<=0 OR raw recovered force<=0.
The first opening-only projection chooses the former whenever both are positive.
An explicit `--normal-work-projection nearest` comparison also considers the
second halfspace. Write c=J^T H^T n, raw force=b-c^T d. Its projection is
d <- d + M^-1 c * raw_force/(c^T M^-1 c). Choose the branch with smaller
squared mass-metric displacement, u^2/(a^T M^-1 a) versus
raw_force^2/(c^T M^-1 c); a zero denominator makes that branch unavailable.
The same incidence relaxation and repeated shared-DOF propagation apply.
Force is still recovered by native code. No force is overwritten or clipped
outside native recovery. This can enlarge a separating displacement; it is not
a guaranteed shortening of the PCG step or a guarantee of collision safety.
The native subsequent DAT remains in place. Record the selected mode explicitly.

Corrections are stored per sparse Jacobian entry, sorted by physical contact
key and then transposed into column order with stable GPU radix sorts. They
are summed in fixed contact-key order for each generalized column. Slot/row
allocation order is not a physical ordering. Do not use unordered floating-point atomics for the displacement update:
the admissible-branch decision is discontinuous and can amplify summation-order
differences. Integer incidence counting may use atomics. This changes no
halfspace formula; repeat trajectory verification is still required.

## Existing assembled diagonal as the projection metric

An explicit `--normal-work-metric diagonal` comparison replaces the physical
inverse mass metric with diag(A)^-1, from the same frozen native assembled
matrix consumed by PCG. Fixed degrees remain fixed. This changes only how a
row's displacement correction is distributed; it does not change A, b, the
normal force law, material stiffness, PCG preconditioning or iteration budget.
For one fixed halfspace this minimizes delta^T diag(A) delta subject to reaching
its boundary. It does not minimize the full A energy and does not restore the
momentum equation. No inverse of the global bulk matrix is formed. Nonpositive
diagonal entries on movable coordinates fail the experiment, not silently fall
back to mass weighting. Compare 8/32/128 projection passes at fixed 5×10.
This diagonal metric is an optimization-cost approximation, not a physical
inverse mass; it need not preserve an isolated pair's center-of-mass motion.

## Physical-acceptance preflight

Before changing DAT acceptance, retain the physical frame-start positions and
the five native accepted anchors. At the final outer, evaluate each stored
state with the same final recovered normal forces and material-point rows.
Record whether any loaded row has positive work, separately for cloth and
rigid-only rows, and choose the latest stored state with no violations. This is
read-only. It does not select or interpolate a new physical state yet. Earlier
anchors are known native accepted endpoints; arbitrary interpolation, editing
rigid proxy vertices, or assuming the immediately preceding anchor is feasible
is not authorized by this preflight. Frequent selection of frame start must
be reported as potential locking, not a stability success.

Record a second, diagnostic count excluding signs smaller than a conservative
FP32 arithmetic forward-error bound. This is not a physical tolerance or an
acceptance-policy change; the strict gate remains separately reported.

`--normal-work-acceptance` applies the strict selection only after the final
outer. It restores both nodal anchor positions and each rigid body's anchor
pose from the same selected native state, before native COMMIT computes velocity.
Keep trial, force recovery, multiplier histories, stiffness, PCG and DAT untouched.
Select the latest of frame start / five native accepted anchors whose loaded
rows all have nonpositive frozen-row work. No interpolation or independent
rigid-proxy edits. This preserves a previously accepted geometric endpoint;
it does not certify a new straight swept path or equilibrium at that endpoint.
Native initialization and the next frame's contact refresh remain unchanged.
Record the selected state, post-selection work, positions and poses; verify
they match the committed state. Repeated frame-start selection is a failure
of movement, not successful low vibration. Cannot combine with trial clipping.

Literature context: Acary, *Energy conservation and dissipation properties of
time-integration methods for nonsmooth elastodynamics with contact*,
https://arxiv.org/abs/1410.2499. Its impulse/velocity energy results require its
stated discretization and impact law; they are not a proof for our truncated
AL/PCG/DAT iterations or a force-sample choice.

## Offline local-factor feasibility reference

Capture native final-outer rows and physical start/end positions and rigid poses
at all 200 frames, with queued GPU copies only. Preserve the
native trajectory and verify observation neutrality. This is not a new runtime
solver or a physical acceptance mode.

Use one [0,1] displacement factor per soft vertex and per rigid body, relative to
the physical frame start. Keep the final recovered normal force fixed for this
feasibility question. Every positive-force row requires nonpositive normal
relative displacement. Maximize retained displacement using an offline LP.
Rigid factors scale translation and the same rotation arc for all body vertices;
bound rotation-versus-chord error conservatively, rather than deforming proxies.
Zero force leaves separation unrestricted. A common translation must not lock.

Report exact reconstructed row work, mesh intersection checks, factor statistics
and retained displacement. Passing work constraints alone does not certify full
VT/EE collision safety, swept-path safety or force balance. In particular, a
partial update from two safe endpoints can introduce collisions. No result is
fed back into the simulation until geometric validity and the intended lifecycle
are established. FP64 is permitted only for this offline reference, as previously
authorized; production and GPU trajectory remain FP32 with current AOT.

The offline reference also compares a joint feasibility problem: add separating
planes for every potentially swept VT/EE pair, not just loaded contact rows.
Cull only disjoint swept AABBs (including rigid arc bounds), shared-vertex
topology pairs, and internal pairs of one rigid body. At physical frame start,
closest-feature normals provide all VT three-corner or EE four-cross-endpoint
separation inequalities. Add ground-plane constraints for all vertices. Preserve
the model's DAT gamma and bound-push budget: permitted projected closure is
min(gamma*g, max(0,g-push)) for starting separation g, rather than allowing exact
surface contact. Use the
same rigid arc remainder bound as for work. No contact radius, penalty force or
history is changed; these are geometric nonintersection bounds, not AL activation.
Check native/proposed mesh intersections and constraint residuals independently.
This offline construction is not a certified FP32 collision detector and is not
a runtime adoption. An infeasible or unverifiable start is a reported failure,
not a discarded candidate or a relaxed gap.

## Sparse local-factor propagation preflight

For saved combined inequalities C*alpha<=b, start at alpha=1. Each row sums
positive-coefficient displacement and its available budget (b plus the magnitude
of negative-coefficient displacement). If closing exceeds budget, propose the
same ratio budget/closing for that row's positive owners. Each owner applies
the minimum proposed factor. Read old factors and write a separate next array;
all reductions are minima, not floating-point atomic sums. Repeat a fixed budget.
This is monotone decreasing propagation, not the exact LP and not native DAT's
zero-start, every-pass feasible algorithm. Finite passes can be infeasible.

The first GPU test only consumes saved sparse reference constraints. Check
native FP32 arithmetic against the offline reference, all residuals, common
motion, and repeated determinism. It is not a runtime trajectory adapter; no
snapshot-derived matrix may be substituted for live collision geometry.

## Live GPU local-factor experiment

`--normal-work-local 8` preserves the native five outer solves and their DAT,
line search and force recovery. Immediately before physical commit, build the
combined work and VT/EE/plane inequalities from the actual frame-start and last
native anchor. Topology exclusions are static; swept bounds, separating normals,
forces and coefficients are recomputed on GPU each frame. No saved matrix or
offline solve enters this path. One factor belongs to each soft vertex/body.

The explicit pass budget runs upper-factor propagation from1. Apply the factors
to physical displacement and matching body poses; leave trial and native force
history unchanged. Original commit computes velocities. Record pre/post work,
factor/constraint residuals and geometric construction errors on GPU; export
after the run. If construction reports invalid geometry, do not publish that
candidate and mark the whole experimental run failed at export. Such a run is
not a successful fallback trajectory. Finite passes and FP32 residuals must be
reported, not treated as proof of strict feasibility or physical acceptance.

Compare native, disabled (compute but do not apply), and enabled runs, with
matching model/settings/current AOT. Validate GPU-generated constraints against
the offline reference before interpreting enabled feedback. No Franka until the
sandwich has physical acceptance.

### Live implementation findings (036; isolated, not adopted)

The128pass final-acceptance factor experiment did not improve vibration despite
reducing endpoint positive work by several orders of magnitude. It retains the
trial force while changing accepted displacement; this is not a coupled
equilibrium solve or a certificate of physical energy dissipation. Finite
propagation and FP32 endpoint reconstruction still leave measured residuals.
Do not promote it to production or declare strict work feasibility. Evidence:
`docs/records/contact-vibration-handoff.md`, result036.

### Timing ablation: after every outer DAT acceptance

The flag `--local-work-every-outer` applies the identical local-factor limiter
after each of the five native outer acceptances, instead of only after the
last. The displacement origin remains the physical timestep start throughout.
Each invocation rebuilds rows from that outer's native recovered force and
current candidate. Native trial, recovery, history, target and5x10 stay unchanged.
Later native outer steps see the modified anchor; whether they improve balance
is an experimental question, not an assumption. Record all1000 factor/residual
states and final-frame diagnostics. Disabled controls must remain bitwise native.

Every-outer publication must also run the existing native ANCHOR_BIND transition
after updating nodal/body anchors. This refreshes positions/reference and body
curve views for the next outer without overwriting trial. An anchor-only write
leaves native refresh views stale and is not this timing comparison.040 is an
incomplete publication diagnostic, not the accepted timing ablation.

The ANCHOR_BIND publication-only disabled control045 is bitwise native.
Every-outer timing experiment041/043 is reproducible but still fails to reduce
shaking; final-only042/044 uses the same corrected geometric directions.

### Increment-start feasibility audit

Read-only record outer4 and5 material rows, recovered normal force and native
feature identity. Evaluate outer4's accepted position against outer5's work
halfspaces, always relative to physical frame start. Classify changed support
by native feature key, not slot order. A newly infeasible starting anchor means
DAT-like shortening of only the next increment is not automatically feasible;
it does not imply contact detection is wrong or the full force-motion problem
is infeasible. Capture remains GPU queued and disabled/previous trajectories
must match bitwise. No new force law or runtime rejection threshold is added.

### Frozen recovery consistency audit

Read-only final-outer snapshots also retain the frozen relative-point origin,
normal component of the affine force derivative, assembled normal force and
the linear predicted relative increment. Evaluate this same affine relation
offline at the predicted endpoint, native DAT endpoint and limited endpoint.
Separate native DAT movement from the additional limiter movement; do not
silently publish any recomputed force. Preserve target, histories, stiffness,
full contact coverage and budgets, and prove observed trajectories bitwise
unchanged. This measures consistency with the captured linear relation, not
nonlinear equilibrium or an instruction to move dual forces to the anchor.

### Include affine reactivation in local factor bounds

Isolated flag `--local-work-affine` adds a constraint for zero recovered-force
rows with nonzero frozen normal response. For rows already carrying force,
retain the existing nonpositive-opening bound. For a zero-force row, choose
the zero-force halfspace if the physical frame origin belongs to it; otherwise
choose the nonpositive-opening halfspace. Both choices contain zero motion.
Normalize the affine-force constraint to displacement units and retain the
rigid rotation remainder bound. All live native rows are considered, including
complete VT/EE/plane coverage; collision bounds and pass budget are unchanged.
This is a conservative fixed-branch restriction, not an optimal disjunctive
solve. It preserves the native stored force AND additionally bounds work for
the frozen response evaluated at the modified endpoint. Never republish those
offline reevaluated forces, alter histories or change stiffness. Disabled
controls and repeated trajectories must be checked before physical conclusions.

The finite-segment closest-direction construction must verify separation of
all four endpoint pairs. If rounding makes that direction nonseparating,
consider the oriented cross product of the two line directions: it is normal
to both supporting lines. Use it only if all four endpoint projections are
nonnegative; otherwise retain the construction failure. This introduces no gap
tolerance, omitted contact or FP64 runtime calculation. Geometry unit kernels
must use the same non-fused FP32 settings as the experimental trajectory.

### Full-force locking audit

Read native mesh and plane recovered force vectors immediately after recovery,
before trial publication and DAT repurpose buffers. Capture the independently
predicted projected affine force alongside them. Export only after stepping.
Use frozen row material weights to assemble soft nodal forces offline and
compare them with membrane/bending gradients and the recorded inertia target
at the actual accepted endpoint. Report this as an endpoint residual using
the retained contact state, not an exact newly detected nonlinear contact solve.
Keep native/shadow/candidate trajectories bitwise unchanged by observation.

For every outer, additionally gather actual recovered total and normal force
onto soft vertices using the captured material weights, and count positive
normal-force rows touching each vertex. Evaluate affine-loaded row coverage at
the actual accepted endpoint after any isolated limiter. These are separate
observations; do not confuse the accepted affine evaluation with republishing
the retained native dual. Queue into preallocated GPU arrays and export after
stepping. Check final-outer nodal sums against the independently saved row
vectors. Require exact unobserved/observed physical-trajectory agreement before
using intermediate-outer force coverage to explain a motion event.

For same-outer energy attribution, queue the native DAT anchor before any
experimental acceptance correction at every outer. When the normal-component
proposal is enabled, also queue its scratch position before factor propagation.
Compare these with the existing final published anchor observation. These three
states isolate the vector proposal and the factor correction; trial-to-anchor
differences do not. Copies remain on the simulation stream until final export.
Require bitwise agreement with the previously observed trajectory and exact
agreement of the final-outer native anchor with the existing row snapshot.

An isolated causal diagnostic may omit publication of the additional limiter
at exactly one CLI-selected physical frame and outer (both one-based). Compute
and record the proposed restriction normally, but leave the native DAT endpoint
untouched on that call. The default has no omission. Match all physical states,
forces and correction input positions before the selected event against the
unmodified limiter run. This tests the consequences of one correction, not a
new production policy or an accepted work-feasible trajectory. Keep all later
native operations and all other limiter calls unchanged; report any subsequent
work or geometric violation rather than hiding it.

### Preserve both work branches during factor propagation

`--local-work-union` requires `--local-work-affine`. Store both conservative
halfspaces for a zero retained-force row with nonzero affine response: opening
nonpositive OR affine force nonpositive. Do not preselect a branch from the
frame origin. At each factor pass leave a row unchanged if either halfspace
is already satisfied. Otherwise calculate the monotone positive-coefficient
shrink for each halfspace; discard a branch whose budget cannot be reached
by that shrink, and choose the feasible branch with smaller squared factor
change. Loaded retained-force rows still require nonpositive opening.

Simultaneous shared-owner reductions can invalidate a previously satisfied
branch; recheck the union on later passes and report its final residual as
the smaller of the two halfspace residuals. This is a finite-pass heuristic,
not a globally optimal disjunctive solve. Geometry, force/history,128passes,
5x10 and all baseline settings stay fixed. Unit cases must include an already
unloaded separating endpoint that the previous fixed branch would reject.

### Normal-component proposal before the geometry/work limiter

An isolated `--local-work-vector N` adds N GPU Jacobi projection passes to
the saved native DAT endpoint before the existing union-factor restriction.
It requires the affine union mode. Project soft vertices using the physical
inverse-mass metric; leave rigid endpoints fixed in this proposal stage.
For a row with retained positive normal force, enforce non-opening. Otherwise
leave it unchanged if opening or affine force is nonpositive; when both are
positive, choose the nearer reachable halfspace in the mass metric. Recompute
violations each pass, using the same frozen normals, material coordinates and
affine force relation. Do not update contact forces, histories or PCG solution.

Gather shared-vertex corrections in stable incidence order and divide by the
maximum incident-row count on a row. This is a finite local proposal, not an
exact disjunctive projection. Build full swept VT/EE and work constraints again
from the physical start to this changed-direction proposal, then run the
existing factor stage. Only publish after successful geometry construction.
Disabled runs execute into scratch arrays without changing native endpoints.
Report vector-pass and factor-pass counts separately; neither is a physical
outer or PCG iteration. Units cover tangential preservation, shared vertices,
unloaded separation and rigid immobility. No production adoption is authorized.
