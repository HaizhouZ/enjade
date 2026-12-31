# MPM Lite through the existing FEM/contact solver

## Geometry and contact ownership

- Each particle sample has four continuous Freudenthal weights on its
  velocity field. It adds no triangles or edges. FEM and rigid meshes
  supply the opposing faces. Bulk radii scale with the cube root of rest
  volume. Sheets use half thickness and lines use their section radius.
- Hold the sample map fixed throughout the step. Apply its transpose to
  forces and use the same map for stiffness, compliance and DAT bounds.
  FEM vertices and rigid motion groups keep independent solve coordinates.
- MeshBudget selects local grid acceptance for eligible meshes. Both auto
  and unit coordinates use this path. Reject scalar or grouped modes when
  the mesh needs independent nodal motion. Plane-only verification may use
  scalar limits. Analytic shapes use their own geometry binding.
- The [contact matrix](../mpm-lite-usage.md#implicit-grid-contact) defines
  point sweeps and supplementary pressure. Implicit forces enter the
  resident solve without adding DAT inequalities or mesh faces.

Use SI units. The joint solver owns limits, drives and rigid reactions.
[Grid transfers](mpm-lite.md) preserve particle history and the eight-node
bulk potential. Signed trial determinants are allowed. Repair reflected or
singular histories before transfer and at commit, skipping plastic flow
on the repaired step.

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
of the four sample corners. A particle has no edges or faces, so a particle VT
response has only one embedded endpoint. All its grid pairs are in
one cell. With G grid slots and T other block rows, packed grid masks
need ceil((S+T)/32) words per row. S is 27 for a single bulk field and
64 for split grids. Other rows need ceil((G+T)/32) words. The packed block
count is bounded by G(S+T)+T(G+T).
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
