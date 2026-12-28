# Articulated DAT

Mesh Hybrid DAT for an articulated body uses maximal-coordinate affine body
dynamics (ABD). `SolverSettings.mesh_hybrid()` selects ABD, joint DAT, point
DAT, eight intermediate passes, a unit-coordinate final LP, ten PCG
iterations, and line search. The number of outer iterations belongs to
`SimulationCfg.sweeps`.

Intermediate updates give each moving rigid body one fraction of its
anchor-to-trial affine displacement. Joint and contact inequalities bound
these fractions. The default `maximal_jacobi` update uses pairwise inequality
elimination and checks the original rows before publishing the accepted motion.
The soft vertices also undergo point DAT. Rigid proxy vertices follow the
accepted body displacement.

Each moving body contributes one motion column. Static endpoints and
world parents contribute no motion. A joint connects two endpoints and
shares their existing columns with contact rows. A ball constrains the
attachment, a revolute joint also aligns its axis, and a fixed joint aligns
the entire frame. A prismatic joint leaves axial translation free.

| Joint | Scalar row capacity | Spatial row capacity |
| --- | ---: | ---: |
| Ball | 6 | 6 |
| Revolute | 12 | 12 |
| Fixed | 24 | 24 |
| Prismatic | 22 | 42 |

## Pairwise Elimination (`maximal_jacobi`)

Pairwise elimination refines only the UBT seed for intermediate
maximal-coordinate Jacobi passes. For $a x - b y \le r$ and $c y - d x \le s$
(positive coefficients), whenever $ac > bd$, $x$ is tightened using
$(cr + bs)/(ac - bd)$, computed in FP64 with conservative denominator
$ac / (1 - 2^{-23})^4 - bd$ when the determinant is strictly positive. The
same-sign extension also allows $d < 0$ in the second inequality; if a
two-positive-coefficient row remains violated, the lower unit-cost column is
retained and the other back-substituted within the accepted lower bound. Each
pass preserves the previous accepted lower bound, certifies all original rows,
and falls back to the standard Jacobi update on rejection. Final LP, dynamics,
and contact search are unchanged.

Mesh Hybrid DAT couples rigid and soft displacements in the final spatial
dual LP. For supported all-dynamic analytic rigid trees over a single
horizontal plane, the final LP uses seven motion components per body by
default. The analytic scalar comparison selects one fraction per body for
the final LP. The final LP retains the joint error inequalities.

**Locked seven-mode LP policy.** For revolute joints the bound includes
both the anchor and trial endpoint errors. This is intentional. Preserve the
envelope and its tolerances. Do not investigate or change this policy unless
the owner explicitly reopens it. The G1 high-iteration drop observations
are tracked as a precision limitation and do not reopen this decision.

The explicit mesh comparison
`SolverComparison(hybrid_joint_solver="primal_simplex_jacobi")` replaces the
intermediate joint update with local primal simplex. The final LP and soft
acceptance retain their configured methods. See [affine body dynamics](affine-body-dynamics.md)
and [joint constraints](robot-articulation.md) for geometry and error bounds.

## Pair constraints

The scalar pair builder reads the same candidate records as local DAT. For an affine
shape, the directional coefficient bounds displacement over its entire
support. A proxy identifies the body and never acts as a moving mesh point.
Each shape–triangle pair yields three endpoint constraints. Edge pairs have
four endpoint constraints, with repeated rigid supports reduced to one.
Plane limits are reduced per owner before row generation.

The intermediate passes propagate body–point limits with the joint rows.
Point–point constraints remain in the active pair pass. When Point DAT is
enabled, projection uses incident contact normals and plane limits.

The final unit LP includes one variable per moving body and one per
independent soft vertex. It uses the original coupled bounds and coefficients
before Jacobi budget splitting. Each live row has at most two owners. Static
bodies and the world parent add no variables. Soft plane limits enter as
variable caps and body plane limits enter as scalar rows. The round rigid-only
path retains its ordered packing and existing spatial or scalar solve.

Compact mixed worlds use the same affine anchor kernel as round rigid
worlds. Soft points precede the rigid surface slots. The swept bounds
read the single motion column owned by each body. With no limiting rows
and no active point pairs, the resident update publishes plane caps and
unit body fractions directly. Both phases index bodies first and soft vertices after the body columns.
Jacobi stores two raw and two normalized coefficients per row in
warp tiles. Body columns are sorted before propagation and repeated body
owners are combined. Point slots have zero body coefficients. The resident
and split schedules use the same mapping for classification, reverse
implications, fallback, budget updates and directed residual checks.

The final solve reuses the two point slots for the original signed
coefficients. The scalar LP packer ranks rigid keys and reads normalized
rigid tiles, or reads ordered mixed endpoints and normalizes them in FP64.
Both sources write the same two seven-wide spans.

Atomic appends do not define a stable order. Before packing, sort only the
active mixed scalar rows by endpoint IDs, coefficient bits and bound bits.
Equal records remain interchangeable. This fixes pivot tie order without
changing any coefficients. Up to 32 rows use direct ranks. Larger lists
merge sorted runs in the inactive Jacobi buffers (Local, Raw, Scale and
Budget), which are dead after the last intermediate pass. No full-capacity
scan or additional per-world allocation is needed.

An affine capsule close to a triangle may have nearly coincident surface
witnesses. If the projected distance iteration is inconclusive, the mixed
geometry kernel refines a separating direction from the shifted capsule
axis and the mesh simplex. It applies the same support gap and witness
tolerance as the original iteration. Round rigid pairs use the dedicated distance kernel first.
The second affine round-pair certificate uses the mesh cross-product
formula for the axis parameters to retain precision for nearly parallel capsules.

For box–mesh contacts, the projection of the witness difference over
both objects must agree with its squared length. An inconsistent result
triggers the same face and edge projections used in mesh DAT, with the
cross-product parameterization for nearly parallel edges. The downstream
directed-rounding clearance checks still apply.

Sphere, capsule, box, cylinder, convex hull and mesh endpoints may be
paired in either order. Round pairs and box–mesh queries retain their
specialized routines. Other convex pairs use support mapping with paired
witnesses. A positive separation requires a separating support plane.
A body owns one motion fraction even when it has no joint.

Rod markers share one fraction per cross section. The scalar solve
combines repeated coefficients before packing and restores the common
fraction to every marker. The spatial solve uses the same grouping.
MPM samples remain dependent on the grid. Mesh contacts use grid rows
and connected rigid groups. Analytic contacts use local grid projection
with scalar DAT verification on the 6D rigid path. ST-FLIP uses its
partitioned boundary and pressure coupling outside the solid DAT LP.
