# Fixed topology coarse correction after native PCG

User authorized 2026-11-13. Diagnostic only, not production adoption.
Start from saved223 complete grasp state with exact restored native control.
Five outer, native RF-PCG inner10, full contact, original physical parameters,
controller, line search and DAT.120steps. No direct full-system solve.

Precompute scalar combinatorial graph-Laplacian eigenvectors once from unique
undirected cloth triangle edges only. Include constant mode; take16 or64 smallest
modes; deterministic starting vector. No geometric coordinates, mass, current
strain or material tangent in mapping construction. Extend each scalar mode to
three Cartesian directions. Append identity directions for free robot solve DOFs
to permit coupled coarse motion. Restrict fixed DOFs and QR the mapping once.
Save eigenvalues, eigenvectors, topology hash and orthogonality/eigen residual.

Minimal isolated intervention: call unchanged native RF10 first. Extract current
complete A and true residual r=b-A*x_native on free DOFs. E=Z^T A Z, solve the small
SPD system E*y=Z^T*r by Cholesky and publish x=x_native+Z*y. Neither contact nor
material is masked. Refresh E every outer; Z stays fixed. This is ONE Galerkin
correction after PCG, not an implementation of an internal two-level PCG
preconditioner. RF history remains the valid native search history. Publish the
float32 total direction and residual recomputed consistently, soft/body outputs
through the established direct-solver adapter interface. No shifts/fallback.

Branches: native disabled (must exactly match223 first accepted step and each
outer ground force/z), body-only coarse space (zero cloth modes), topology16,
topology64. Each reuses identical full initial state. Body-only isolates the effect
of adding cloth topology from improving robot solve coordinates alone. These are
extra small-space work, not free10-iteration equivalents. Report prototype costs
separately; no performance acceptance from a host reference.

Validate complete operator decoding against native residual identity at each
first solve; coarse projected residual near zero before float32 publication,
nonnegative correction energy r^T Z E^-1 Z^T r, actual publication residual, and
no physical changes on disabled branch. Check current coarse matrix symmetry and
SPD; fail on unsupported/asymmetric/singular input, no silent repair. Record full
trajectory, per-outer forces/positions, configured mapping and source/current AOT.
Report one-second grip survival and motion, not residual as physical acceptance.
The host prototype measures E asymmetry before factorization, rejects relative
asymmetry above1e-6, and explicitly averages E with E^T only for assembly roundoff.
It still checks the resulting projected residual against the original complete A
(relative coarse residual <=1e-5). No eigenvalue shift or singularity fallback.

2026-11-13 user requests removing body-only contribution. With --cloth-only,
coarse Z has only cloth topology columns and zero rows for all robot coordinates.
Do not append robot identity columns; omit body-only branch. Native complete
coupled PCG still includes robot DOFs unchanged. Run native/topology16/topology64
with48/192 coarse dimensions and the same223 state/budgets. Coarse correction
cannot directly change robot displacement; coupling remains in native PCG and
subsequent outer updates. Report separately from226's mixed coarse space.

2026-11-13 user requests coarse correction before PCG. --coarse-before selects
x0=Z(Z^T A Z)^-1 Z^T b, then original native RF10 solves A*delta=b-A*x0.
Restore original RHS and publish x0+delta with residual for original A,b. Keep
native RF history and stopping rules for the residual equation. No post-PCG
coarse correction or projected/deflated PCG operator. The pure-cloth mapping,
initial223 state,5outer,control and120steps match the preceding post-correction
experiment. Disabled remains native. Record coarse residual before PCG and the
final projected residual separately; ordinary PCG need not preserve coarse
orthogonality. Restore original RHS even on failure. CPU diagnostic only.
