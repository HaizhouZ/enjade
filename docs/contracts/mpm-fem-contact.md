# MPM Lite through the existing FEM/contact solver

2026-10-06 user explicitly selects the existing FEM/rigid-contact path. This replaces the unimplemented independent collider proposal.

1. Particle unload supplies grid nodal mass/momentum and one-point hexahedral material moments. Preserve the eight-node incremental potential; do not replace cells with tetrahedra.
2. Materials can use a supplied closed surface as their collision representation, with no added particle mass or membrane stiffness. By default each skin sample uses bilinear displacement interpolation on the nearest Cartesian cell face, with exactly four grid corners. Preserve its initial geometric offset from that face; do not snap the material surface to a voxel boundary. Hold this binding fixed during the physical step. The constructor subdivides the supplied surface until its longest edge is no larger than the grid spacing. Topology remains fixed during each step. [Fracture events](../material-usage.md#paper-interfaces-and-fracture) can replace supported meshes between steps.
3. Existing LocalPCG owns the joint solve, native normal complementarity, rigid DOFs and solid friction. The MPM operator contributes bulk gradient/tangent and eliminates the dependent collision vertices using the interpolation and its transpose. Contact work and cross-body terms must satisfy the same adjoint map. No independent velocity/position projection is added.
4. Existing DAT owns feasible geometry. In explicit mesh Hybrid DAT with stable solids and local_dat enabled, expand each endpoint inequality over its embedded grid nodes, merge repeated columns, and lift accepted nodal motion back to samples. For supported grid contacts, MeshBudget determines the need for local DAT from the topology independently of the requested acceptance mode. Default auto and explicit unit both select nodal acceptance. Reject scalar or grouped requests during configuration, including world replacement. Plane-only or inter-field limits can still use scalar verification without mesh constraints. Rod bundles use the same admission rule and retain section constraints. Analytic proxies have a separate binding. Independent surface truncation is forbidden. Dynamic body factors remain in the existing joint feasible-acceptance constraints.
5. Load the accepted grid gradient into particle material history; retain accepted contact samples, independent FEM and rigid state. In particle-contact mode, publish the accepted sample as particle position. The default transfer uses its displacement divided by dt as particle velocity. Check the published position against the transfer domain. For stable explicit elastic surfaces use trilinear grid advection for interior particles and center gradients for history. The grid itself resets at the next unload. Failed determinant/contact checks terminate the step; no silent fallback.

The coupled operator, DAT embedding invariant, dynamic reaction/friction and full drop trajectory are required acceptance checks. Existing cloth/FEM scenes without this component must retain their current path and results.

One MPM domain may include named materials with closed surfaces and materials with particle samples. Each surface belongs to one field. A single velocity field exchanges momentum through the grid, so it generates no internal mesh pairs. When FEM or rigid geometry shares the world, the common contact filter checks field ownership. Distinct fracture fields remain eligible for contact. Native articulated joints may be supplied alongside the body list, using body-local IDs. Their constraints, drives and state remain owned by the existing joint component and participate in the same joint solve. Analytic planes and mesh contacts use the shared complementarity path. RF is not exposed by this bridge. All quantities are SI.

An optional independent metre-unit shell or tetrahedral FEM Model contributes its existing mass, materials and pins to the same solve. Its vertices retain independent DAT ownership; only dependent surface rows are eliminated.

Stable solid trial cells allow signed determinants. Repair singular or reflected particle histories before unload and after load, preserving plastic history for that step.

For any solid MPM law, omitting the material surface selects particle-sampled contact: one dependent vertex per particle and no MPM collision triangles/edges. Existing FEM/rigid surfaces supply the triangle side of contact. Particle samples require four continuous tetrahedral weights. Face interpolation would offset their force application point. Both skin and particle maps use the exact adjoint and shared DAT ownership. Particle contact thickness is the configured radius ratio times the cube root of rest volume for both response and DAT. Publish the accepted samples as particle positions and derive particle velocity from their accepted displacement divided by dt; center-based gradient and material-history loading remain unchanged. This intentionally replaces composite position interpolation; it does not claim equivalence to the original particle advection. Elastic materials still require their explicit closed surface.

Construction-time vertex reordering must preserve collision membership and DAT ownership as geometric identities. Reorder the collision mask with vertices, and remap DAT representative vertex IDs into the new numbering as well as reordering group entries. The original model remains unchanged; representatives must still refer directly to themselves.

## Direct BSR Integration

Collision geometric identities are separated from solve indices. Each physical step compacts grid nodes with nonzero mass on GPU, followed contiguously by independent FEM nodes and 6-DOF rigid or 12-DOF affine bodies; dependent surface points and empty slots own no solve rows. Stable geometric indices are preserved for contact persistence and DAT. Active counts and index maps update on GPU without host readbacks. Standalone and coupled FEM share the element factors, vertex forces, inertia and upper-triangular material block sums. The coupled path maps those blocks to compact solve rows and keeps the MPM grid operator matrix-free.

FEM, rigid and contact contributions share a BSR matrix. The hexahedral tangent acts directly on search directions.

Direct contact assembly assigns one CTA per contact, merging repeated solve-node Jacobians in shared memory and atomically accumulating unique upper-triangular blocks into the final BSR (lower triangle references transposes). Rigid self-blocks remain owned by the rigid reduction. Bulk/FEM/rigid terms initialize final values first, contact accumulation follows, and deformable block-inverse preconditioners finalize afterward. Because FP atomic reductions are not bit-deterministic, acceptance verifies independent LHS/RHS oracles and physical tolerances in both eager and CUDA-graph modes.

## Matrix-free mixed solids

The matrix-free solver applies the hexahedral tangent directly. Its
mixed operator uses a warp per contact or FEM row and a lane per
material cell. Soft block inversion and prescribed-DOF masking happen
at PCG initialization. Rigid bodies keep their complete 6 by 6 inverse.
The [resident PCG kernel](pcg.md) traverses the compact rows directly.
It uses grid barriers for each dependency between products, residual
updates and directions. No BSR partition construction is required.

For mixed rods, PCR and block Jacobi own disjoint rows. MeshBudget
reserves PCR workers and assigns the remaining blocks to Jacobi when
the two applications can overlap. With one block or a saturated batch,
all workers update the residual together before applying PCR. Both
schedules use the same cooperative kernel during capture and eager
execution. The resident MAC pressure solve uses the current boundary
motion and publishes impulses before the next coupled update.

For stable sparse transfer, build the structural graph from the same
live slots and sample map as numeric assembly. Include each material
row, rigid coupling and diagonal. An active plane adds the full clique
of the four sample corners. Explicit contact skins need unrestricted
column indices. A particle has no edges or faces, so a particle VT
response has only one embedded endpoint. All its grid pairs are in
one cell. With G grid slots and T other block rows, grid row masks
need ceil((27+T)/32) words each and other rows need ceil((G+T)/32).
The corresponding block count is bounded by G(27+T)+T(G+T).
Report status 2048 on invalid stencil support and 1024 on pool overflow.

## Native contact complementarity (2026-11-20)

MPM contact uses the shared physical-force FB or minmap law. Before response publication, assembly prepares the contact-free diagonal in the compact grid, independent FEM and rigid solve coordinates. Contact composes each geometric Jacobian with the four-corner embedding and sums coefficients for every repeated solve coordinate before computing normal and tangent compliance. Prescribed coordinates have zero compliance. Plane and mesh contacts use the same mapping, response, assembly and recovery, including rigid reactions and joints. The packed geometric ABI remains unchanged.


## Mixed mesh acceptance in unit coordinates

Preclip the grid by the analytic planes and independent particle fields.
Cover all partial grid motions along the three axes and six face
diagonals. For a full chord D and nodal chords d_i, write the accepted
motion as `(sum w_i alpha_i) D + sum alpha_i w_i (d_i - D)`. The first
term uses one common segment parameter for all coordinates. Bound the
second by summing positive and negative residuals separately per axis.
Include any overshoot of the sum of the weights above one. A candidate
with cancelling nodal velocities can still constrain individual nodes.

The cache expands the residual box to at least one eighth of the
configured cache slack. It bounds the cached radial reach by the chord
length plus the box half-diagonal. This allows the cache to cover small
variations of the residual without changing the actual radius used by
row screening and rotation. Zero slack disables this extra padding.
The plane kernel starts at the first independent vertex for this mixed
solve. The grid preclip has already limited every closing embedded
contribution. Regular DAT continues to visit every collision vertex.

Each VT or EE inequality compares a pair of endpoints. An embedded
endpoint contributes up to four signed normal projections and uses no
LP column of its own. Independent FEM points use their original plane
caps. A connected group of moving bodies uses one fraction along the
native rigid curves and the minimum of its members' plane caps. Static
supports do not merge moving branches. Intermediate graph passes may
skip packing and relaxation when no row binds. The final query uses
the same Hybrid DAT admission solver as other spatial solves.

For an embedded point against a rigid triangle, a second valid frame
moves with the triangle. Let `s` be the path fraction, `W` the
cross-product matrix of the rotation vector, `t` the translation,
`r` the point relative to the rigid origin and `d` any partial
point displacement. In that frame the point follows
`exp(-s W) (r + d - s t)`. For a reference normal `n`, the linear
change is `n·d - s n·(t + W r)`. Orthogonality of the rotation and
the integral Taylor remainder bound the omitted projection by
`s |W n| (|W r|/2 + max|d| + |t|)` for `0 <= s <= 1`.
The coverage sphere supplies `D = max|d|`. For rotation magnitude
`θ = |W| < 1`, also use the signed second-order bound below. Set
`H = W n`, `K = W H` and `d = Σ w_i α_i d_i`, with each acceptance
`α_i` independently in [0, 1]. The possible loss in projection is at
most `s` times the sum of the following terms.

* `max(0, H·t − K·r/2)`
* `Σ w_i max(0, −H·d_i, −(H + K/2)·d_i)`
* `|H| θ ((|W r| + θ D)/6 + |t|/2)`

The first term retains the common sign of arm curvature and translation.
The second takes both endpoints of the remaining linear function of
`s` for each node. The last bounds Taylor remainders. Use the smaller
of the two valid loss bounds. Choose one frame for the
whole triangle. In the rotating frame all three inequalities share
one left side and the smallest original projected gap suffices.
EE, affine motions and other contacts retain their original frame.
This bound can still limit the commanded angle.

## Initial overlap between particle fields

A zero-opening field split leaves every position unchanged. In compressed
material two samples from opposite lips can already be closer than the sum
of their collision radii. For each such pair define the initial gap
`g = |xp-xq| - (rp+rq) < 0`. The default `recover_overlap` uses the elastic
modulus of the material, an effective section `π min(rp,rq)²` and length
`rp+rq` to define a normal spring of stiffness `k`. With reduced mass `m*`,
let `τ = sqrt(m*/k)`. Backward Euler on the critically damped spring from
rest after inelastic arrest gives the target normal speed
`(-g) dt / (dt+τ)²`. This is a contact model for compressed samples. It
does not measure fracture toughness. Faster outward motion receives no
additional particle impulse. Coincident centers lack a normal and signal
an error.

The particle predictor uses the same symmetric degree weighting as
closing contacts. The grid projection then targets the remaining deficit
after P2G, elastic solves and any previously accepted displacement. With
`n` the current unit normal and `u` the proposed grid increments, a row
has blocks `J_i = ±w_i n` on the two four-node supports. The positive
deficit is the target displacement minus the change in center distance
since step start minus `J u`. It is recomputed from the original gap so
that outer iterations do not apply the same recovery distance repeatedly.

For each free node let `d_i` count incident initially penetrating pairs
and `M_i` be its lumped mass. Each row divides its deficit by
`Σ_i d_i |J_i|²/M_i`. Zero denominators have no free direction. Accumulate
the resulting multiplier times `J_i/M_i` in separate scratch before adding
it to the trial displacement. Cauchy–Schwarz at each node bounds the
squared norm of the sum of impulses by the number of rows times the sum
of squared norms. This gives a diagonal upper bound on the simultaneous
row update. For two fully free supports the weighted sum of each row's
nodal impulses vanishes. Pinned boundaries, later unilateral limits and
the distinct transfer mass maps preclude a global conservation guarantee.

The existing field and plane limits and final DAT verification still
operate on the modified motion. They may shorten the recovery. No position
is overwritten after acceptance. The geometric gap at the cut itself is
reported separately from subsequent accepted steps.

## Partial particle cuts

Accepted rigid-contact forces use the transpose of the solver's four-node
embedding. Normalize by nodal mass and gather the load to particles using
their mass and the same particle-to-cell and cell-to-grid weights used in
the solve. This diagnostic load is never applied a second time.

During initialization build a reference neighbour graph independently of
the contact mesh. Fit relative radial velocities over intact neighbours
to remove translation and spin. Accumulate positive force work on material
points. The peak work relative to the local fracture energy selects the
seed outside the existing front. Exclude the reference neighbourhood
covered by the transfer support on each bank from duplicate nucleation.
Use the accepted contact points and the length of resolved edge contacts
to estimate the tangent via force-weighted spatial covariance. Estimate the
direction of incidence from the rigid velocity relative to the material
field. Filter both over a grid cell shear transit time. A stationary patch
uses the contact resultant. Degenerate patches use principal elastic stretch.

Interpolate transverse load centroids at grid spacing along the tangent.
The resulting profile separates two tentative velocity fields. A section
commits only when a crossing bond actually fails. A subsequent section can
split either bank, even while the original banks remain linked. The GPU
compacts live bonds at fixed addresses, joins fields connected by surviving
bonds and updates adjacency and proxy membership in the same frame.
Unspent work stays on the originating material point. Only connectivity
changes, without adding an opening impulse.

### Explicit geometry edits

A finite disk may translate along a segment in the cut plane. Test
the distance of each plane intersection to that segment, including
both end caps. Use the accepted geometry throughout the stroke.
A crossing can lie inside the sweep even when the projections of
both material endpoints are outside it.

First check whether the swept disk contains the full
cross-section of each selected particle field. The conservative test
bounds the radius at each crossing by interpolation of endpoint radii.
If this does not certify complete separation, identify reference pairs
from opposite sides of the current cut plane within a horizon
`δ = √3 (cbrt(V_i) + cbrt(V_j)) / 2`. This covers one body diagonal on
a regular cubic sampling. Use immutable material coordinates for the
neighbour lookup and accepted positions for segment intersections.
Only intersected links are severed. A miss does not change state.
Sparse sampling can leave the interface unresolved.

Each surviving pair has two distinct fields, initial length `L` taken
at insertion, and elastic energy `k (l-L)² / 2` at current length `l`.
With Young's modulus `E`, use
`k = 15 E V_i V_j / (2 π δ³ L²)`.
For an isotropic continuum of unordered pairs in a ball, the directional
average of the fourth power of a direction cosine is 1/5. Multiplication
by the ball volume and the half weight of unordered pairs matches the
energy density of a uniaxial extension with modulus E. This gives a
stiffness scale. A sampled finite cut has a different orientation
distribution. A newly inserted link starts stress-free even in prestressed
material. The bulk particles keep their deformation and plastic history.
The links have no separate plasticity variable. In contact damage mode,
partition each endpoint's work among its surviving crossing links.
Add only tensile elastic
energy `k max(l-L, 0)² / 2`. A link breaks when this reaches
`Gc 4 V_i V_j / (π δ⁴)`. The area normalization follows from integrating
the normal projection over a half ball. The result is a local estimate
that depends on sampling. The separate strain polling API keeps its
tensile log strain criterion.

For unit separation direction `n`, use `H = k n nᵀ + h (I - n nᵀ)` with
`h = k max(0, 1-L/l)`. This drops negative transverse curvature under
compression. Both endpoints use the continuous four-node interpolation
of their particle contacts on the same active grid.
With the signed endpoint stencils J, assemble the force by
the adjoint Jᵀ, add the blocks `w² H` to the Jacobi diagonal and apply
`Jᵀ H J` inside the existing matrix-free PCG loop. Distinct field IDs
guarantee disjoint endpoint stencils. Bonded neighbours are omitted only
from inter-field sphere contact while the link survives. Removing a link
restores that contact. External VT/EE searches and unilateral limits
still operate on the proposed motion.

Connect the fields joined by links before computing the common free
translation from incoming momentum. A remote FEM mesh with no contact
rows can use that same correction. Skip it when there is a fixed grid
node, an analytic support plane, external contact history or an active
mesh clipping row. Subsequent DAT can shorten the motion. A field number
alone no longer identifies a separate fragment.

Topology edits use the host to build the reference graph. Repeated cuts
preserve surviving pairs by particle ID and leave their stiffness and
rest lengths unchanged. An explicit ligament strain check breaks each
link with tensile log strain above its threshold. The event records the
removed spring potential, with no additional velocity impulse. When the
field layout is unchanged, compact surviving links at fixed device
addresses and refresh the contact adjacency and connectivity roots.
The live count can shrink to zero without recapturing the graph.
Resolution, bond anisotropy and the absence of a calibrated fracture
energy limit interpretation of the crack tip.

## Contact state across a topology event

The editor resolves the selected material before looking for a blade hit.
The grid, dependent samples, rod tubes, independent FEM elements and rigid
geometry occupy different ranges in one world. The same simplex subdivision
handles FEM and the MPM collision skin. Section rods retain their own
orientation, strain and torque state. A rod bundle stages its replacement
graph and transfers unchanged inputs before publication. FEM and rod edits
use the same vertex ancestry map for unchanged material spans. World
replacement includes history migration and optional graph recapture in
one transaction. A failed migration or capture restores the previous
bindings. In-place field edits can retain the graph if all required
storage is already reserved.

With section rods, both intermediate and terminal DAT passes project
section motion, apply any required field or plane limits and expand the
swept grid bounds before VT/EE search. The spatial solver uses world
indices for ring constraints. The compact grid layout subtracts the
dependent sample count from each ring offset when grouping LP columns.
Projection and plane limits still use world indices.
`MeshBudget` selects this layout from the topology. Disabling local grid
contact in a supported MPM mesh bundle is an error.

Each named proxy owns a particle range. A fracture retires the affected
proxy as a whole. No collision faces are inserted along the section.
Reserved particle slots and proxy slots share a device membership mask.
Candidate generation covers the union. A positive vertex membership enables
contact and a zero excludes the feature. A negative membership reserves swept
clearance for a dormant particle, including its collision radius. This protects
the next accepted anchor during compaction. Only positive slots contribute
compliant contact forces, contact work or fluid wall impulses. Mesh history
retires through normal row renewal. The switch clears old plane slots.
Intact surfaces keep their original triangles and can be refined if
a separate topology edit requires rebuilding a stretched mesh.
Explicit edits outside resident contact damage rebind through the world
transaction, preserving retained samples and transferring external loads.

### Commit and rollback

[Topology](../../src/enjade/model/topology.py) selects the material and records
committed events. [FEM](../../src/enjade/model/fem_cut.py) owns subdivision and
plastic history transfer. [MPM](../../src/enjade/model/mpm_cut.py) owns field
separation and particle motion. [Rod](../../src/enjade/solver/rod.py) splits
strands and distributes loads. The planners share
[blade geometry](../../src/enjade/model/cut_geometry.py).

Each planner returns a [topology change](../../src/enjade/model/topology_change.py)
against the accepted state. A geometry edit identifies one replacement span,
its old vertex IDs and the channels to write. Assembly preserves the other
materials, including their plastic history. Migration and any bonded sheet or
editable ST-FLIP wall rebind must succeed before the editor publishes an event.
A failed build restores the simulation bindings or discards the candidate rod
bundle. A directly replaced strand invalidates a fixed ST-FLIP binding. Rebind
that flow before advancing it.

When the layout stays fixed, a cut can stage particle labels on device and
copy them to the captured address at commit. Shrinking a ligament reuses the
captured buffers and restores the previous links on a failed write. Neither
operation rebuilds the solver or changes contact vertex IDs.

The event runs between accepted steps. Particle cuts, shell or volume
remeshing and CUDA Cosserat strand replacement use the same
[contact remapper](../../src/enjade/contact/remap.py). The source is the
previous accepted slot list. Every retained row needs both the reduced
feature pair and its original geometric carrier. Matching only corners
can attach an impulse to the wrong side of a newly opened interface.

* A particle split with unchanged collision order shifts every feature
  by the change in grid prefix. An opening invalidates contacts incident
  on a displaced sample.
* For a mesh rebuild, map each old vertex to a unique stationary child.
  Match edges by endpoint IDs and faces by ordered triples. Reject
  ambiguous or missing matches and changes in canonical pair order.
  Analytic shape order is preserved when rebuilding the same bodies.
* A strand cut keeps the exact accepted contact rings for unique sections
  whose position and frame are unchanged, including spans behind an
  internal support. These use the same feature map as other strands and
  the independent material tail. New tips and moved rings require new
  mesh contacts.

Compact surviving slots in the original row order. Copy contact weights,
force, stiffness, normal, episode state, carrier IDs and optional area
weights. Reuse the fresh descending free list with a shortened live
count. Never transfer scratch hashes, previous assembly ranks or epochs.
The new assembly needs a complete incidence build on its first sweep.
`MeshBudget` sets the number of participating grid-stride workers. The
accepted slot count determines coverage.

### Separation at publication

With self-contact enabled, FEM and rod tubes use an
automatic opening for an omitted or zero `gap`. Its nominal width is

```
max(contact.radius + 2 * thickness, contact.rest_exclusion) + 4 * contact.dat_epsilon
```

Thickness is the maximum one-sided FEM collision thickness or the tube's
collision thickness. The clearance avoids
loading the compliant layer just because a vertex was duplicated. The
last term supplies rounding margin. A positive tool gap overrides this
choice. Pure particle edits create no duplicate surface and retain their
zero-displacement option. When self-contact is off there is no automatic
opening.

Each cut uses the ordinary displacement and momentum transfer below.
The staged world checks the proposed motion before publication.
From the first solve, the ordinary VT and EE distance,
admission, response and DAT rules apply. No edit history enters the
contact kernels. An offset along a blade cannot prescribe the distance
between all oblique features. Obstructed edits can fail, and opening
part of a connected sheet can change its elastic energy.

For fluid feedback, each MPM sample receives its share of the impulse at
the wall. The moment of that impulse about the sample enters the APIC
affine velocity through the grid second moment. This also works for a
single supporting sample and collinear supports.

### Support planes at an imposed opening

The event uses the same effective plane radius as force assembly, in
addition to each sample's collision thickness. A negative plane radius
inherits the contact radius. An explicit zero uses the physical thickness
alone. Search margins only affect detection. For an existing penetration,
constrain the opening to avoid increasing it. A minimum-norm common
translation can satisfy multiple planes without changing the relative
gap. This calculation is shared by FEM, particle samples and rod tubes.

### Relative motion during an edit

After remeshing and transferring state, let d be the prescribed displacement
and g the requested gap. For duplicated mesh samples initialize a fraction
min(1, (2h + 32ε) / g) of d, where h is the maximum collision half-thickness
of the edited mesh and ε is dat_epsilon. The default extra margin is 32 µm.
This separates the two skins before querying distance gradients. The
initial fraction is outside the continuous check. An obstacle entirely
inside this distance can be missed. Exposed particles start at their
accepted positions even when the same domain also contains a skin.

The solver tests the remaining straight displacement with its ordinary
swept search, plane constraints and DAT. Obstacles stay at the accepted
pose. Read the smallest allowed fraction across the motion owners, including
the shared MPM group. Advance all edited vertices by that fraction and
repeat when the closest feature changes. A blocked path, invalid geometry
or exhaustion of 16 searches rejects the entire edit. Partial publication
would invalidate the momentum and history transfer. The operation advances
neither the world clock nor the material state.

### Particle opening and momentum

For a positive opening on a particle-contact model, work independently
on each pre-cut connected component, including any surviving ligament.
Subtract its mass-weighted mean from the signed half-gap displacements.
A supporting plane can require an additional common translation.
Check the actual float32 endpoints against the interpolation domain and
the stationary mesh. For particles of distinct parents also check their
relative segment at closest approach. Do not deepen a pre-existing overlap.
Reject obstruction before replacing the world. Translate contact targets
by the same displacements. Preserve the pending sample kinematics and
targets on untouched components, including when grid storage grows.

Let x and y denote positions before and after opening, v the old
velocity and u the old parent mean velocity. For each particle form r
relative to its own new child's mass center. Compute the parent deficit
and inertia summed about the individual child centers.

    dL = sum (x - y) cross m (v - u)
    I  = sum m ((r dot r) Id - r r^T)
    v_new = v + (pinv(I) dL) cross r

This is the minimum mass-norm correction with zero linear impulse on
every child. A singleton cannot spin. Collinear particles recover only
the representable part. The correction concerns intrinsic orbital angular
momentum at the event. For each moved point also transfer the intrinsic
angular momentum of the affine velocity. Update only the skew part of
G using the [grid second moment](../math/mpm-lite.md#opening-a-cut).
The symmetric strain rate, deformation, plastic volume and accumulated
plastic strain retain their physical meaning. The stored float32
gradient of every stationary point is unchanged. Reset uses the new G.
An imposed opening can change kinetic energy. It gives no guarantee for future grid
transfers or constrained motion about a fixed world origin.

### FEM mass and momentum

Let `A` interpolate original vertices onto new vertices and `m` be the
lumped mass. Require `Aᵀ m_new = m_old`. Start with the child volume
estimate, then scale each interior edge mass by the smaller ratio of
available to proposed mass at its two endpoints. Split the remaining
mass at each original vertex among its copies by their support volumes.
This preserves the mass integral of any linearly interpolated nodal
quantity, including position before opening and velocity.

On a free piece subtract the mass-weighted mean opening. Compute the
angular deficit of each pre-cut connected component in its translating
frame, accounting for the change in quadrature. Find the connected
components of the child mesh, including intact ligaments. Use the
summed inertia about each child's own free mass center in the same
pseudoinverse as for MPM. Each child separately receives zero net
linear impulse. No change is applied to
unaffected components. Plane clearance can require an additional
translation. Prescribed or collinear nodes can leave uncorrectable
angular components. The transfer does not impose kinetic energy
conservation or resolve simultaneous blade motion.

### Supported mesh cuts

For opposite clamps on a through cut, use two scalar functions with
unit value on their respective lips and zero values on the other lip
and fixed nodes. Minimize the integrated squared gradient on the
unopened material triangles or tetrahedra, using linear shape functions.
The event uses one sparse solve with two right hand sides per affected
component. Scale the two modes to give the requested displacement jump
and zero mass-weighted mean shift. The analogous section profile is
linear in reference arc length. The mesh lift changes the geometric
strain. It is independent of the constitutive law and does not minimize
elastic energy. Retain orientation and clearance checks before publication.

### Material geometry across successive edits

After the first FEM split, store unopened material positions in FEM order,
independent of the MPM grid prefix and rigid tail. Interpolate them on
each subsequent split and retain them when saving the model. Reset still
starts in the opened geometric configuration. Old snapshots without this
field use their saved geometry as the initial material chart.

For both triangles and tetrahedra, carry the inverse rest map through
the inverse child basis transform. Use reference volume or area for mass
partition. Subdivide shell areas and intrinsic edge lengths independently
of plastic stretch. Original subedges keep signed hinge history. For new
diagonals, estimate plate rigidity and damping with the componentwise
median of the three parent side coefficients after removing the dual
height scaling. This estimate is robust to one scored side. Multiple
damaged sides can bias it.

When an MPM grid grows or a rod tube changes length, copy the unchanged
FEM history into the new model before binding it. This makes reset and
live history agree. Restore rigid commands, joint state and uniquely
matched plane and feature contacts through the common coupling transfer.
