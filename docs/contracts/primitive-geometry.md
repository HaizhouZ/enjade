# Primitive geometry in the existing contact pipeline

Status: GJK removal and direct distance adopted under explicit user authorization
(2026-10-13). Verification and performance acceptance are recorded separately.

The authorized scope is (1) one contact-point geometry interface consumed by the
existing force/AL/Jacobian code, (2) shape bounds and narrowphase inside the existing
search/contact framework, and (3) whole-shape geometry for the existing DAT passes.
Remove unused remnants of the previous shape route as part of this work. Native
triangle inputs retain their current specialized arithmetic and scheduling.
Use the existing rigid pose/motion buffers directly; do not migrate or mirror them.

1. The supported pair-distance domain is sphere/capsule versus a point or whole
   triangle, sphere/capsule pairs, and cylinder versus a point. Distance uses a
   fixed finite closest-feature calculation inside the existing geometry branch.
   Capsule/triangle includes endpoints, all three edges and face intersection;
   it must not sample triangle vertices in place of whole-triangle distance.
   GJK, simplex iteration and iterative fallback are absent. Unsupported pairs
   return the existing invalid-geometry status and fail the step; retaining
   serialized box/convex/cylinder data is not a promise of pair-distance support.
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
   For polyhedral distance support, exactly tied maximizing vertices use their
   centroid; box support uses zero on an exactly perpendicular local axis. These
   Plane samples likewise return geometry and availability, not feature IDs that
   reset contact history; the original plane active/normal rules own history.
   These support points lie on the same supporting face, avoiding a corner bias in
   symmetric single-point contact. No tolerance expands the tie set.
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

Sphere/capsule affine images against sphere/capsule images or mesh points,
edges and whole triangles use a constrained convex closest-point calculation
inside the same geometry call. It minimizes squared Euclidean distance over
local balls and bounded axial coordinates (and the mesh simplex). Projected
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
and final axis refinement. No pair result is reused across calls.

The witness distance and support-plane lower bound certify termination to
64 FP32 eps times the pair's geometric scale; exhaustion is invalid geometry,
not a rigid fallback. Overlap/roundoff-zero distance uses the existing
zero-distance status and retained-normal convention. No GJK, second contact
lifecycle, CPU solve or geometry-dependent dynamics budget is introduced.
The existing finite direct-distance calculation remains unchanged for 6D bodies.
Unsupported affine pair kinds fail explicitly. The affine extension covers
spheres and capsules; affine cylinder pair distances are not silently evaluated
with rigid formulas.


## Affine Joint DAT with sphere and capsule self-contact

Pure rigid sphere and capsule models can enable self-contact with
`affine_bodies=True` and `joint_dat=True`. Joint filters and explicit
body exclusions still apply. Initial intersections are rejected before
capture. Analytic Joint DAT still rejects mixed mesh surfaces, soft
vertices, convex parts and non-round primitives.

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
