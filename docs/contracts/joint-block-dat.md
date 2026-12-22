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

The explicit mesh comparison
`SolverComparison(hybrid_joint_solver="primal_simplex_jacobi")` replaces the
intermediate joint update with local primal simplex. The final LP and soft
acceptance retain their configured methods. See [affine body dynamics](affine-body-dynamics.md)
and [joint constraints](robot-articulation.md) for geometry and error bounds.
