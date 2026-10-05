# Membrane tangent

Authorized 2026-10-05 as a fix for artificial normal stiffness in two-robot cloth grasping. This component owns the shared membrane force and approximate tangent consumed by VBD initialization and local PCG action. Material parameters, stable Neo-Hookean energy/force, metric damping and outer state transitions remain unchanged.

For a nondegenerate triangle, separate the deformation-gradient variations into the current tangent plane and its orthogonal normal. Retain the cross-column cofactor derivative in the tangent plane, projecting its two analytic base modes before adding the positive area-gradient outer product. In the two normal coordinates, use the positive-semidefinite projection of the actual energy Hessian. At a stress-free flat rest state the normal curvature must vanish, including after a rigid rotation. All coordinate blocks and matrix-free actions must consume the same correction; no independent per-vertex projection is permitted. At stress-free rest the full element tangent must match the energy Hessian, including rigid rotations and cross-vertex blocks.

Compute the two-dimensional spectral correction analytically in registers from the existing geometry. Do not assemble or store element matrices, add geometry caches, call a factorization library, or add launches. The existing clamped area and bounded normal handle collapsed geometry; preserve finite force/action and positive-semidefinite curvature in this limit. Other materials and contact tangents retain their current paths.

Verification covers rest normal modes, rotated rest states, stretched/compressed and near-collapsed triangles, element symmetry/PSD, diagonal/action agreement and the unchanged energy gradient. Complete scenario validation uses the same input, iteration budget and damping as the failing run; timing is measured with Nsight.

The same-vertex diagonal of the cross-column term cancels; diagonal/action agreement alone is therefore insufficient. Neither this construction nor separate block projection is claimed to be the nearest PSD projection of the entire element Hessian.
