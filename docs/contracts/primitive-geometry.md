# Primitive geometry in the existing contact pipeline

Status: GJK removal and direct distance adopted under explicit user authorization
(2026-10-13). Verification and performance acceptance are recorded separately.

The authorized scope is (1) one contact-point geometry interface consumed by the
existing force/AL/Jacobian code, (2) shape bounds and narrowphase inside the existing
search/contact framework, and (3) whole-shape geometry for the existing DAT passes.
Remove unused remnants of the previous shape route as part of this work. Native
triangle inputs retain their current specialized arithmetic and scheduling.
Use the existing rigid pose/motion buffers directly; do not migrate or mirror them.

1. Sphere, capsule, box, capped cylinder and convex polyhedron can each
   contact every shape in that set or a mesh point, edge or whole triangle.
   A rigid sphere or capsule uses segment distances with its radius removed.
   A transformed box retains its dedicated mesh query. Other polyhedral pairs
   use the packed face loops, triangulated as fans. Both directions of
   edge/face distance are required. A face pair can skip this calculation
   when the separation of its coordinate intervals exceeds the best
   feasible distance plus an FP32 margin. An interval bound never replaces
   a witness distance. A positive boundary distance needs a
   separation or containment check. If every polygon boundary triangle
   is certified disjoint from a curved solid and its center is outside
   the polygon, convexity excludes containment. For mesh features, recover
   the normal from the active face or edge if rounded witnesses lose it. A cylinder uses
   a radial disk and an independent axial interval. Rigid point and sphere
   queries clamp both coordinates. Edges and capsule axes use the monotone
   derivative of squared point distance. Triangles test the plane minimizer
   and the edges visible from that minimizer. Closed convex solids use their
   outward face fans and a center containment test. Parallel cylinders use
   disk and interval distances. For skew axes, restrict the closest infinite
   axes one height at a time. Each excluded height requires one cap solve,
   with a chord clamp and a scalar derivative root. Both scalar searches
   use 32 bisections in double precision. Subtract spherical radii by moving
   the corresponding witness toward the cylinder. For a parallel capsule
   axis, use the midpoint of the overlapping heights. For a plane parallel
   to the cylinder axis, prefer the side midpoint when it lies on the face.
   For a segment parallel to a cap, intersect its parameter interval with
   the disk chord and use the midpoint. Test parallelism at the precision
   of the input frames (eight FP32 eps), before the FP64 root search.
   Use a near-parallel tie only when the tilt cannot close the gap.
   Project centered cylinder witnesses onto the actual second cylinder.
   No GJK or iterative simplex search participates in the query.
   Geometry is stored in each body's center-of-mass frame. Each collision
   instance has stable identity, dimensions and local transform. Rendering
   triangles do not also collide when their representation is replaced.
   Analytic-only bodies require no rendering mesh. Empty input geometry must
   allocate only the routing points required by their analytic shapes, without
   changing body inertia or adding collision triangles.
2. The existing search owns candidate discovery, incremental coverage, filtering,
   capacity and failure. Geometry supplies complete swept bounds, owner and
   identity decoding. Shape/triangle, shape/shape and standalone vertex coverage
   belong to the existing query domain, not a second BVH/cache/pair lifecycle.
   Analytic bounds use actual world-axis support extrema, extended conservatively
   over the complete proposed rigid translation and rotation. Routing-point
   distance from the body origin must not inflate these bounds. The existing
   coverage guard latches these bounds with the query anchor and invalidates
   coverage when any bound expands beyond its cached slack, including rotation
   about a stationary routing point. Geometry bounds share the existing search
   workspace and publication; no additional search stage is introduced.
3. The existing candidate and previous-live consumers evaluate current anchor
   geometry. Each primitive pair has one closest-point contact, identified by its
   two input geometries, as with the original triangle pair. Geometry returns
   distance, normal, material points, soft weights and validity; closest-feature
   changes do not change the pair identity. No convex patch/feature-ID clipping
   route owns birth, filtering or lifetime. Existing slots alone own matching,
   warmstart, episode, retirement, birth and CSR. Their original distance/episode
   rule applies to every representation. At zero distance, the original retained
   normal/weights convention also preserves the corresponding material points.
   Candidate scans skip existing pair identities before geometry evaluation.
   For polyhedra the witness displacement and transformed face normals are
   checked against whole-shape supports. At micron-scale gaps the subtraction
   of FP32 witnesses can lose the normal direction. Plane samples retain their
   own active/normal history and do not reset it on a change of feature.
4. The existing force, AL, diagonal and action consumers evaluate the frozen local
   rigid contact points at the required prior/trial pose, with the existing rigid
   Jacobian. Routing IDs do not supply an analytic contact's position. Preserve
   coupled blocks, friction, AL law, PCG/RF and iteration budgets. Point motion
   retains the native translation-plus-cross-product evaluation for both mesh
   and analytic witnesses; adding an inactive shape must not replace native
   mesh point arithmetic with a separately expanded Jacobian product.
5. DAT geometry bounds the entire participating shape and rotation path. Supply
   whole-shape support gaps and conservative motion coefficients to the existing
   relative-acceptance workspace. Shape/plane limits participate before the
   existing two passes. Retain one factor per body and one anchor publication.

Only geometry data, geometry calculations and their necessary interface bindings,
plus DAT special handling, may be added. No ShapeContacts/ShapeGeometry manager,
independent shape queue/history/cache, secondary sorting/CSR, repair publication,
extra acceptance loop, CCD fallback, private stream or runtime compilation.
Distance intermediates stay local where their consumers permit it;
persistent geometry belongs to the existing slots. Invalid geometry and overflow
remain explicit failures. Force contacts cannot substitute for DAT coverage.

Verify candidate completeness with an exhaustive oracle, contact virtual work and
matrix identities, prior slip/AL and slot lifecycle, whole-shape DAT, units,
world isolation, reset and graph replay. Require unchanged triangle regressions
and complete Franka 45x45, 20x5 RF, dt=1/120 trajectories at W1/W8. Compare full-step
and stage Nsight measurements on identical builds/inputs; no speed claim follows
from launch count alone. PCG contact Jacobians must agree when used, without
folding its separate general per-frame integration into this task.

## Full affine bodies (2026-11-12)

For twelve-coordinate bodies, geometry consumes the actual affine frame and
increment, with their native strides. Support points use the affine image;
material witnesses use the inverse frame. Whole-shape DAT bounds the linear
motion of every material point, without a rigid angular-curvature term.

Transformed spheres, capsules and cylinders against each other or mesh points,
edges and whole triangles use a constrained convex closest-point calculation
inside the same geometry call. It minimizes squared Euclidean distance over
local balls or disks and bounded axial coordinates (and the mesh simplex). Projected
accelerated gradient uses a safe operator norm bound and at most 256 iterations.
Triangle-face normals and capsule-axis/edge cross products provide feasible
witness seeds and candidate supporting planes. They are accepted only through
the same distance certificate; no feature is assumed active. The best valid
support lower bound is retained during the local geometry solve.
For two round primitives, first estimate normals from shifted capsule axes
for up to 16 steps. A sphere has zero axis length. The witness points and
support planes use the full affine matrices. Accept this early result only
when the support lower bound exceeds the zero-distance tolerance and the
upper and lower bounds differ by at most one quarter of that tolerance.
Otherwise use the full projected solve with its original iteration budget
and final axis refinement. In that refinement, transform a cylinder's
radial support in the disk plane and account for its axial interval
separately. Determine the disk flag independently for each endpoint.
A centered trial for a cylinder pair uses the same support certificate.
For a disk against a ball, the first half of the final refinement uses
the disk plane spanned by the transformed radial axes. For two rims or
a rim and a mesh edge, a stalled projected solve can try up to eight
Newton steps on the active tangents. On a triangle, choose the nearest
edge to the current feasible witness and keep the full triangle for the
support test. Reproject each trial, then compare
the witness distance against the support bound of the complete shapes.
Failure to certify continues to the axis refinement. If these stages
cannot certify a cylinder against a simplex, project the extreme vertex
onto the cap in the metric of its transformed disk. Require a feasible
disk point and the same whole-shape bound. Preserve a converged centered
witness when an entire edge is parallel to the cap.

For an affine curved shape against a polygon, check candidate normals
against both whole shapes. A feasible witness matching the whole-shape
bound can end a ball or capsule query. For a cylinder, try its generator
midpoint and retain ties for moment-arm selection when needed. An edge
can also have a closest point in the interior of the cap. Seed the solve
from the closest point on the cylinder axis as well as the radial support.
No pair result is reused across calls.

The convergence tolerance is 64 FP32 eps times the pair's geometric scale.
A canonical cylinder/edge query keeps the axis/edge seed after reduction
from a triangle. Support bounds certify separation or convergence only.
Positive distances come from feasible witness points. An unresolved
query cannot certify a safe opening.

## Distance coverage

The build checks the product of packed shape kinds, opposing kinds or
mesh simplices, pose layouts and raw or canonical queries. Run
`python -m pytest -q tests/test_rigid_geometry.py -k "support_pair or centered_contact"`
on GPU to exercise that inventory with Hypothesis. Opposing support
planes set a known gap before the device call. Both query modes use the
same inputs, with canonical indices read from the packed contact table.
The probe repeats the production distance query after each reduction.
The test decodes the final key, checks the force stencil and reconstructs
the mesh witness from its signed weights. The impact contract in
`tests/test_mpm_stable.py` replays the graph workload eagerly, checking
surface membership, force weights and separation of each original skin
triangle at every accepted outer iterate.
The separate VT/EE checks live in `tests/contracts/test_pair_coverage.py`.

## Topology openings

The staged world uses the regular swept BVH and DAT queries for both rigid
and affine shapes. Rigid anchors hold the accepted pose throughout the edit.
For the clearance convention and failure policy see
[relative motion during an edit](mpm-fem-contact.md#relative-motion-during-an-edit).

## Affine Joint DAT with sphere and capsule self-contact

Pure rigid sphere and capsule models can enable self-contact with
`affine_bodies=True` and `joint_dat=True`. Joint filters and explicit
body exclusions still apply. Initial intersections are rejected before
capture. Mesh, soft and non-round endpoints use the corresponding mixed
rows. The round-only specialization is selected only for eligible geometry.
Response, persistence and DAT bind their distance kernels from the same
model geometry flags. A single analytic body with only boxes, spheres or
capsules can contact mesh features without a polyhedron-pair query.

The search uses the trial minus anchor affine increment. For each
admitted pair it supplies the support gap g and signed lower bounds
dA and dB on normal displacement over the two full shapes. Each rigid
pair has two duplicate endpoints per shape in the existing contact
record. One inequality covers all four endpoint combinations.

    -dA * xA - dB * xB <= max(0, dat_gamma * g - dat_bound_push)

Here xA and xB are the accepted motion fractions, and g includes the
search's numerical allowance. A static body has no motion column.
The joint solver processes these inequalities with the ground and
joint limits during every intermediate sweep. Hybrid DAT uses the same
body fractions in the coupled terminal LP whenever dynamic primitive
pairs are enabled. Independent scaling of seven affine modes would
invalidate this bound. The spatial plane-only path remains available
when the model has no dynamic pairs.

Rigid rows have zero soft coefficients, so their unused soft indices
hold stable source keys for the scalar LP. Sort by joint and lane,
plane entry or ordered proxy ids before simplex tie breaking. Only
candidate pages are reused across steps. Distances, normals and motion
bounds are evaluated at the current anchor.

### Shared mesh witnesses

When an analytic shape contacts a mesh, adjacent triangles may report the
same edge or vertex. For response history, recompute the witness, normal
and material weights using the vertices of the reduced feature in canonical
order before inserting the contact. Otherwise the first triangle to claim
a hash slot can change the forces even when the keys agree. Each reduction
lowers the dimension, so a face needs at most two additional evaluations.
This rule applies to both new and retained contacts. Candidate distance
queries without a history key still use their original carrier.
