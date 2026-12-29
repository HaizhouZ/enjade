# MPM Lite through the existing FEM/contact solver

2026-10-06 user explicitly selects the existing FEM/rigid-contact path. This replaces the unimplemented independent collider proposal.

1. Particle unload supplies grid nodal mass/momentum and one-point hexahedral material moments. Preserve the eight-node incremental potential; do not replace cells with tetrahedra.
2. Materials can use a supplied closed surface as their collision representation, with no added particle mass or membrane stiffness. By default each skin sample uses bilinear displacement interpolation on the nearest Cartesian cell face, with exactly four grid corners. Preserve its initial geometric offset from that face; do not snap the material surface to a voxel boundary. Hold this binding fixed during the physical step. The constructor subdivides the supplied surface until its longest edge is no larger than the grid spacing. Topology remains fixed during each step.
3. Existing LocalPCG owns the joint solve, native normal complementarity, rigid DOFs and solid friction. The MPM operator contributes bulk gradient/tangent and eliminates the dependent collision vertices using the interpolation and its transpose. Contact work and cross-body terms must satisfy the same adjoint map. No independent velocity/position projection is added.
4. Existing DAT owns feasible geometry. In explicit mesh Hybrid DAT with stable solids and local_dat enabled, expand each endpoint inequality over its embedded grid nodes, merge repeated columns, and lift accepted nodal motion back to samples. For supported grid contacts, MeshBudget determines the need for local DAT from the topology independently of the requested acceptance mode. Default auto and explicit unit both select nodal acceptance. Reject scalar or grouped requests during configuration. Plane-only limits can still use scalar verification without mesh constraints. Rod bundles use the same admission rule and retain section constraints. Analytic proxies have a separate binding. Independent surface truncation is forbidden. Dynamic body factors remain in the existing joint feasible-acceptance constraints.
5. Load the accepted grid gradient into particle material history; retain accepted contact samples, independent FEM and rigid state. In particle-contact mode, publish the accepted sample as particle position. The default transfer uses its displacement divided by dt as particle velocity. Check the published position against the transfer domain. For stable explicit elastic surfaces use trilinear grid advection for interior particles and center gradients for history. The grid itself resets at the next unload. Failed determinant/contact checks terminate the step; no silent fallback.

The coupled operator, DAT embedding invariant, dynamic reaction/friction and full drop trajectory are required acceptance checks. Existing cloth/FEM scenes without this component must retain their current path and results.

One MPM domain may include named materials with closed surfaces and materials with particle samples. All materials share one velocity grid. The common contact filter excludes internal MPM pairs. Native articulated joints may be supplied alongside the body list, using body-local IDs. Their constraints, drives and state remain owned by the existing joint component and participate in the same joint solve. Analytic planes and mesh contacts use the shared complementarity path. RF is not exposed by this bridge. All quantities are SI.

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

Preclip the grid by the analytic planes.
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
