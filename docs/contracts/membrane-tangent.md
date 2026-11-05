# Membrane tangent

Authorized2026-10-12: use old-normal/new-tangent as the sole production membrane approximation. This supersedes the2026-10-05 normal spectral projection. Material parameters, stable Neo-Hookean energy/force, metric damping and outer state transitions remain unchanged.

For a nondegenerate triangle, separate deformation-gradient variations into the current tangent plane and its orthogonal normal. Retain the corrected cross-column cofactor derivative in the tangent plane, projecting its two analytic base modes before adding the positive area-gradient outer product. The normal block uses the old positive approximation defined in [membrane tangent math](../math/membrane-tangent.md). There is no alternate normal formula, runtime selector or per-example substitution.

Material preparation emits forces and shared tangent factors. BSR diagonal and off-diagonal blocks consume the same factors; do not also construct an unused per-corner Hessian from the removed local solver. Retain all current traversal, storage, launch and ownership rules. The existing clamped area and bounded normal handle collapsed geometry; preserve finite force/action and positive-semidefinite curvature in this limit. Other materials and contact tangents retain their current paths.

Verification covers independent normal-block values, rotated rest states, stretched/compressed and near-collapsed triangles, tangent-plane agreement at rest, symmetry/PSD, diagonal/action agreement and the unchanged energy gradient. The normal block is an approximation and remains nonzero at stress-free rest; it must not be tested or described as the exact full energy Hessian. Complete scenarios retain their physical inputs and numerical budgets.
