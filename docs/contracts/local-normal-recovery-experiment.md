# Local normal scale with current native linear recovery

Isolated diagnostic, not a production update. Historical full-native stiffness
controls used nonlinear endpoint force updates; current production uses frozen
linear force recovery. Test their combination without importing the historical
host BSR publisher or changing friction/history bookkeeping.

Use original native curved-split model, initialized state and controls:10ms,
5outer,PCG10,RFon,LSoff,DAT2,one substep,6D,200frames,two repetitions. Arms:
original native; extra native assembly with identical restored response; and
local normal stiffness with the same assembly schedule. Baseline is original
native contact, without area weights or pressure/history adapters.

Before the one PCG solve, save actual native row response. Temporarily zero only
mesh row tangents and invoke the existing native assembly to read the bulk
operator diagonal. Analytic plane contact remains in this diagonal, matching
the previous experiment's definition. Restore original response. This avoids
subtracting large FP32 contact stiffness from a small bulk diagonal. No inverse
bulk solve or new PCG preconditioner. It costs extra assemblies in this diagnostic.
The unchanged-response arm must reproduce native matrix, RHS and complete
trajectory bitwise before the numerical intervention is considered valid.

For each mesh row, construct its frozen relative-motion Jacobian J, with soft
translations and rigid6D coordinates. On free DOFs, let D=diag(bulk), and use

    s_e = (n_e^T J_e) D^-1 (J_e^T n_e),  k_normal,e = 100 / s_e.

The100 is the old experimental1% regularizer's inverse, reused without tuning;
it is not derived as a universal material constant. Zero-compliance fixed rows
retain original penalty. Native tangential penalty remains k_e. Evaluate native
conditional normal offset and Coulomb law with the changed normal coefficient.
Active tangent is episode*(k_t I+(k_n-k_t)n n^T), plus original normal damping.
Zero force still means zero curvature. All geometry, identity, stored lambda/k,
episode, DAT and native nonlinear penalty-growth criterion remain unchanged.
Rebuild numeric membership, assemble with native kernels, then run one native
PCG10 and the existing frozen linear force recovery/projection.

Simulation computations remain FP32. Offline FP64 algebra checks may inspect
snapshots but never provide trajectories. Record diagonal positivity, response
oracles, unchanged geometry/history, support/active membership, complete
trajectories and repeatability. No Franka or production adoption unless sandwich
acceptance is actually established. Low motion alone cannot certify contact.
