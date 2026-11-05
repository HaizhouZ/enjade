# Native coupled contact mode diagnostic

Offline FP64 diagnostic only, not a new contact law or runtime solver. All
simulation state remains native FP32 with the versioned curved-split fixture,
10ms, 5 outer x PCG10, RF on, line search off, DAT2 and current native AOT.
Read frozen assembled systems before native PCG and its actual displacement
after PCG. Preserve every row and original scheduling. The full 200-frame
read-only capture must match the existing native trajectory bitwise.

Reconstruct the complete soft/6D matrix A and mesh relative-point Jacobian J
at the recorded trial and rigid trial centers. Verify symmetry and agreement
between A*dx and the recorded native RHS/residual. Do not freeze dynamic bodies.
Remove only the mesh Gram K=J^T H J and mesh force J^T f in FP64 to obtain B
and r. B includes the original planes, materials and inertia. Reject a failed
positive-definiteness check; do not shift or clamp B to make the analysis pass.

The exact frozen quadratic is

    1/2 dx^T B dx - r^T dx + 1/2 sum_e ||H_e^(1/2)(J_e dx-y_e)||^2,
    y_e=H_e^+ f_e.

For B=L L^T diagonalize C=L^-1 K L^-T=U diag(mu) U^T. Reconstruct
dx=L^-T U diag(1/(1+mu)) U^T L^-1 (r+J^T f), and separate mesh-force
and remaining-RHS contributions. Verify against an independent direct solve.
For the largest actual upward soft PCG increment report signed modal
contributions, not additive percentages of vector norms. mu compares mesh
curvature against B; it is not a physical vibration frequency. Full matrix
precision and native solve residual limits must remain visible.

This distinguishes high cumulative stiffness from forcing along weakly
constrained directions. Common positive scaling of a row's force and Hessian
leaves y_e unchanged; it changes the weighting of potentially conflicting
relative-motion targets. The diagnostic tests this distinction on actual
systems, without installing an exact solve or altering runtime budgets.

Offline analysis may join a verified identical-trajectory before/after capture
by canonical key, requiring byte-identical frozen response and history after
alignment. Choose the vertex with greatest actual accepted relative-height
increase; observe vertex z minus the cloth mean z. Report trial/anchor mismatch
separately so cancellation of frame-initial free fall is not called overshoot.
At the frozen active set and frozen Coulomb scale, split the row force into
its incoming multiplier term and the remainder; this is a linear RHS
decomposition only, not a history-off nonlinear trajectory.
