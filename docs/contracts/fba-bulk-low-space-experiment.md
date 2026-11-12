# FBA bulk low eigenspace diagnostic

Authorized 2026-11-13: use the bulk matrix low-frequency space to correct the
current FBA primal experiment. Diagnostic, no production adoption.

Use exactly231 fixtures/upstream NH local projection and actual PD SPD A.
Once during setup compute64 smallest eigenpairs of the full scalar A via
shift-invert eigsh. Do not remove pinned equations, substitute a topology
Laplacian, alter material, timestep, five PD iterations or RF-PCG10 slots.
Validate orthogonality and eigen residuals relative to each eigenvalue; all
lambda positive. Basis and eigenvalues remain fixed because this upstream PD A
is constant. XYZ use the same basis, total coarse dimension192.

For each original residual r=b-Ax, compute x0=Q diag(lambda)^-1 Q^T r onGPU.
Then unchanged RF-PCG solves A y=r-Ax0 and publish x+x0+y. Preserve RF history
reset at timestep/retained across PD iterations. This is a coarse initial
correction, not a second post correction, deflation, or a physical force change.
Use original FP64 A, eigenvectors and coarse dot products; publish FP32 increments
consistent with231 vectors. Save first r/x0/remainder/y/total. Check independent
host coarse and RF recurrence and original residual identity offline.

Disabled --bulk-low-modes 0 must match231 primal; capture unchanged first system
and report complete motion. All modes/outputs use fresh directories. Native
upstream inverse231 remains the reference. Count600 corrections/solves.
Record precompute and stepping costs without claiming fused-kernel or production
speed: this is a separate GPU coarse operation, not zero-overhead integration.
No per-outer coarse Cholesky: eigenbasis makes the exact reduced matrix diagonal;
precomputation itself uses a sparse factorization and is reported separately.

Use a deterministic starting vector, one inverse refinement and reduced
Rayleigh-Ritz diagonalization in precomputation to suppress 1e12 pin-row
eigenvector noise. Validate eigen residual below1e-8 and orthogonality1e-10.

Control evidence includes unchanged legacy RF module hash, identical first A/b/x,
zero coarse-kernel calls when disabled, and same-executable repeats to measure
floating reduction sensitivity. Do not claim bitwise full-trajectory identity
when the reference itself is nondeterministic; retain this failure explicitly
and compare outcomes with the observed native spread, without tuning baseline.
