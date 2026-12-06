# Articulated DAT

Mesh Hybrid DAT for an articulated body uses maximal-coordinate affine body
dynamics (ABD). `SolverSettings.mesh_hybrid()` selects ABD, joint DAT, point
DAT, eight intermediate passes, a unit-coordinate final LP, ten PCG
iterations, and line search. The number of outer iterations belongs to
`SimulationCfg.sweeps`.

Intermediate updates give each moving rigid body one fraction of its
anchor-to-trial affine displacement. Joint and contact inequalities bound
these fractions. The default `maximal_jacobi` update uses
[pairwise inequality elimination](joint-pair-ubt.md) and checks the original
rows before publishing the accepted motion. The soft vertices also undergo
point DAT. Rigid proxy vertices follow the accepted body displacement.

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
