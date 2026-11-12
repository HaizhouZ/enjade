# FBA bulk inverse isolation

Authorized2026-11-13: distinguish bulk inverse from local projection using the
previous primal path. Diagnostic only. Reuse the historical GPU PrimalPCG
module, recovered from153 source evidence, as fba_primal_reference.py; do not
execute its archived launcher or restore contact-law candidates into production.
Its prior caller used native bulk, not upstream PD. The new adapter instead
consumes upstream FBA's own constant PD matrix and projected RHS.

Use230 pure-cloth fixtures exactly. Disabled upstream5PD must reproduce230
q/v exactly before candidate runs. Candidate leaves all local projections,
pin targets, prediction, velocities, matrices, five PD iterations and dt intact.
Replace only global solve by x_new=x_current+delta where
A delta=b-A*x_current. Compute this residual with original FP64 PD A and
published FP32 b/x, then cast toFP32 for the recovered GPU block RF-PCG.
User explicitly requires the same material and SPD. All PCG actions use the
same originalFP64 scalar PD coefficients as the inverse, withFP32 vector
input/output. Upload3x3 identity-block coefficients inFP32 only to form the
old local preconditioner. Preserve every matrix entry and penalized pin row;
do not remove equations or exact-fix pins. No alternative Hessian/PSD projection.
No contacts. Native local3x3 block preconditioner,10 slots with RF consuming
one slot, history zero each timestep and retained across5PD iterations.
No post inverse recovery or second solve. Upstream factorization may still
execute during setup to preserve initialization, but its solve is unused
in candidate stepping. No host matrix/vector transfers during candidate step.

Use upstream existing local-global CUDA graph to capture recovered primal
enqueue, without nested graph capture. Freeze first solve's residual/delta
and count all600 global solves onGPU. Verify residual identity and first RF
solution against current independent host recurrence offline. Record coarse
operator identity, preconditioner FP32 rounding, residual norms, positive diagnostic,
actual projection calls via original unchanged loop, and full q/v motion.
This isolates replacing bulk inverse inside FBA; comparison with Vertex still
contains PD linearization and constitutive differences, not projection alone.
No production adoption or equal-time performance claim.

Observe the exact matrix object passed into upstream factorization, not a
reassembled approximation. Both observed control and candidate freeze their first
original RHS/state/residual onGPU. --observe-primal delegates every solve to the
upstream inverse; complete q/v must match230 before candidate execution.
