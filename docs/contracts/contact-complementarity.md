# Native contact complementarity

User-authorized physical-force integration, 2026-11-10.

1. Read transported physical normal and tangent force as the sole history.
   There is no solve-multiplier field, inverse, frame-entry mapping or zero/re-add.
2. Freeze geometry and contact-free bulk diagonal. Reduce compliance separately
   along the normal and the two deterministic tangent axes.
3. Evaluate both minmap and FB at the current signed geometric gap including collision thickness. Use this gap for assembly, penalty growth and every force-work sample. Each law publishes zero previous-depth offset for both mesh and plane contact.
   For both laws use the physical normal and radial tangent equations in
   [mathematics](../math/fb-physical-force.md). Normal and tangent coefficients
   are derived independently; neither copies the other's derivative.
   Use the incoming normal load for the tangent Coulomb radius by default.
   When assembly freezing is disabled, use the nonnegative normal affine intercept. If the tangent history
   lies outside this new disk, project a local evaluation copy onto the disk
   before the radial complementarity calculation. Persistent physical history remains unchanged.
   Inputs already inside the disk follow the original calculation unchanged.
   Use this single rule for mesh, analytic and plane contacts, including work search.
   This domain repair prevents a negative radial denominator from silently
   disabling friction; it is not an AL fallback or a history reset.
   Evaluate the retained radial expression without subtractive cancellation:
   a tiny positive force must not select the static response through a rounded
   zero denominator. This numerical repair does not change the frozen law.
   Evaluate finite final force/curvature without constructing an overflowing
   intermediate radial coefficient. Use an algebraically equivalent reciprocal
   expression when appropriate, including its zero-denominator limit; do not
   discard tiny retained histories or alter parameters to avoid overflow.
4. Publish affine force and full symmetric curvature. Assembly and selected-step
   recovery use those same values, followed by physical Coulomb projection.
   Save only the resulting physical force.
5. Force-work search evaluates this same physical-force law with frozen history
   and compliance along the candidate displacement. Mesh line search uses
   endpoint work by default and optionally supports Gauss 4/8 quadrature.
6. The selectable contact forms are FB (default) and minmap. They share the physical-force formulation, normal and tangent compliance, Coulomb disk, recovery and work. Only the scalar complementarity function changes. Explicit historical AL models must select a supported law before running. The same contract applies to embedded MPM contact.

Physical force transport retains identity/normal validity, Coulomb transport,
new-contact zero initialization and existing episode/area ownership. Disabling
loaded decay preserves both components. No secondary multiplier is transported.
Signed affine normal intercepts and zero-force/nonzero-curvature rows are retained
until physical recovery. This is the069 variable replacement, not an equivalence
claim for the older weighted block. Component checks do not establish scene
acceptance; sandwich precedes Franka acceptance.

## Bulk diagonal interface

Assembly owns the contact-free scalar diagonal in the current solve coordinates.
It evaluates material factors once per outer and reduces their diagonal with
inertia, before normal-response evaluation. Soft material incidence preserves the
existing ordered contributions. The reduction consumes the same factors as BSR,
not another material model or a contact-subtracted assembled matrix.
Fixed or zero-mass soft DOFs publish zero movable compliance; invalid nonpositive
or nonfinite dynamic diagonals set the existing assembly diagnostic. No epsilon
or old-penalty fallback is used. This field is transient, rebuilt each outer,
and participates in capture/reset through its assembly owner.

Rigid and ABD values must use the actual generalized solve basis and include
their bulk inertia/material/joint terms while excluding contact. A soft-only
diagonal is not sufficient for mixed-contact response or physical acceptance.

ABD prepares its current basis, bulk matrix and bulk RHS before contact response.
After contact evaluation it adds the transformed contact partials to those
prepared values, then constructs the usual body preconditioner. Inertia,
orthogonality and joints are included once; the preparation does not construct
a bulk inverse. The prepared matrix/RHS remain in the body's existing storage;
only the scalar diagonal is additionally published to assembly for compliance.
The monolithic assembly remains the baseline during verification, not an
automatic fallback on failure.

## Geometry, area and response publication

For the new normal forms, geometry publication transports history and writes
current geometry only. Existing support refresh then supplies the incidence for
the current area partition. Area preparation publishes its factor without
evaluating force. Bulk preparation precedes a single response publication, which
registers numerical rows with force or curvature before numeric assembly reads them.
Both contact forms use the same publication order.

Contact owns the current normal Jacobian reduction. All contributions to an
identical soft vertex or rigid generalized coordinate are summed before squaring
and dividing by the bulk diagonal. Use the actual current 6D lever arm or ABD
basis, including analytic witness points. Prescribed columns have zero movable
compliance. A row with no movable column contributes no solver response; a
nonfinite compliance is diagnosed. No independent inverse or inner solve is
introduced.

Area-normalized history is converted to physical-force coordinates consistently:
with current area factor A, pass A*s as the compliance of the stored physical force,
then multiply both returned force and response by A exactly once. Episode
scales both as before. The current partition is frozen through recovery. Neither
the previous partition nor a force-dependent area rule is substituted.

## Contact continuity during complementarity iteration
Within the existing geometric detection scope, retain a candidate and its physical history when the trial signed gap crosses zero. Trial gap alone does not retire a row or reset its history. The selected complementarity law determines its force and response during the coupled solve; separated zero force is a converged condition, not a separate publication switch. Geometric retirement remains distance based, without an episode bypass. DAT coverage is independent, and DAT acceptance does not rewrite recovered force.

## Compliant finger–cloth contact

A rigid body can opt into a finite compliant layer against deformable mesh vertices using its `soft_contact_width` in scene length units. Zero selects the ordinary contact response. Set the two finger bodies to 0.0001 in a metre scene with a 0.0005 contact radius to reproduce the tested layer. The existing row owns normal response, friction, work search and recovery. Pair admission and DAT keep their existing boundaries.

Production contact laws are FB and min-map. Both default to the incoming normal load for tangent assembly and the recovered normal load for final projection.

### Default contact distances and confinement diagnostics
The automatic search distance targets 1 mm including thickness and must cover activation. Explicit margins retain surface-relative semantics. FB starts 0.5 mm outside the surface. The existing compliant branch spans 0.1 mm by default, capped by the offset. A zero width disables it. Apply the same width in assembly, line search and recovery. For live normal rows J d >= b after allowing the compliant width, warn on a verified nonnegative certificate with J^T y = 0, sum(y) = 1 and b^T y > 0 within numerical tolerances. No force history, particular contact topology or fixed point is required. Diagnostics never change the solve.

### Coulomb radius by stage

`freeze_friction_limit` selects which stages reuse the nonnegative incoming normal multiplier in the refreshed contact frame. The default `assembly` uses it for tangent assembly and line search. Recovery evaluates the same linearized response and projects the resulting tangent using the updated normal load. A new unloaded contact therefore has zero initial friction capacity. The normal solve, area weights and episode weights are unchanged.

`neither` uses predicted and recovered loads. `both` uses the incoming load for both stages. `recovery` uses predicted and incoming loads. The latter two options can retain excess friction during unloading. Saved boolean values map to `both` and `neither` respectively for true and false.
