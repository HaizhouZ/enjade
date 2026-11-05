# Sliding friction tangent control

Isolated experiment under the ongoing contact-discretization investigation; not
an approved production update. Same saved original-native curved-split scene,
initial state,10ms,5outer×PCG10,RFon,LSoff,DAT2,one substep,6D bodies. Run native,
no-op hooked control, and sliding-tangent intervention, each twice for200frames.
No area weighting, direct solve, new preconditioner, numerical epsilon tuning,
penalty/history modification, extra outer or extra assembly. Preserve all VT/EE
and plane detection, response force, topology, geometry and lifetime.

At the ordinary post-refresh/pre-assembly boundary only, inspect the same frozen
mesh contact state. With unit normal n, P=I-nnᵀ, tangent trial force
z=P(lambda-k slip), radius L=mu fn, and t=z/|z|, the existing Coulomb disk is
Pi_L(z). Holding fn fixed, the negative derivative with respect to tangential
slip is kP when |z|<=L, and k L/|z| (P-ttᵀ) when |z|>L>0. Use the existing
published normal force divided by episode to evaluate L, retaining native normal
branch evaluation. Only already force-active sliding rows with positive radius
are changed. Native no-friction/zero-force rows remain untouched.

Replace H by H - episode*k*P + episode*k*L/|z|*(P-ttᵀ). Native normal tangent,
normal damping, force and episode remain unchanged. This is the symmetric
fixed-normal-force friction derivative; it deliberately omits the nonsymmetric
normal-force/friction coupling, just as the existing SPD approximation does.
Do not label it the full Coulomb Jacobian or an FB formulation. Existing recovery
uses this exact packed H for F-H*J*dx before its unchanged projection. Keep the
native response summary intact; area weighting is disabled and the summary is
not an assembly/recovery consumer for this configuration.

Validate the formula with central differences away from the sliding boundary,
PSD and normal-direction invariants. Audit unchanged force, identity, history,
numeric membership and no-op neutrality. Compare stored current native baseline
bitwise to the archive. Store per-outer snapshots on existing diagnostic frames,
actual controls, sources/AOT, both repeats and raw motion metrics. CPU FP64 is
allowed only for offline oracles, all simulation work is FP32. If the first case
is not visually quiet, do not claim acceptance or proceed to Franka.
