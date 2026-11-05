# Joint contact projection diagnostic

Experimental offline reference only; awaiting approval for any production
adoption. This document does not amend contact-storage or the production solver.
Use frozen native FP32 snapshots, converted to FP64 on CPU for analysis; never
write an oracle result back into a simulation. No changed physical parameters,
preconditioner, outer/PCG/DAT budgets or VT/EE detection.

For every live native row take its normal and interpolation at the saved anchor,
its trial point, physical radius and original relaxed offset. Define the normal
relative-displacement Jacobian J and bound b = radius - n·x - offset. The feasible
set is C={z:Jz>=b}. Because offset>=0, this is exactly the zero-penetration region
of the existing conditional effective-depth function, but does not encode its
jump at depth zero or friction. Keep all live rows, including zero force.

First test feasibility by a linear program. If rigid motion is frozen, label
that restriction explicitly; allow free rigid translation/rotation in a
separate feasibility check before inferring mutually inconsistent geometry.
A positive optimum of min t, Jz+t>=b, t>=0 yields a quantified violation; verify
the primal residual and nonnegative dual Farkas witness rather than relying on
solver status. This establishes only frozen-linearized compatibility.

For a feasible soft-only frozen-rigid set, a mathematical reference reaction is
k(P_C(-F_old/k)+F_old/k), using the original k_initial and the assembled nodal
normal history F_old. It is the gradient reaction of squared distance to C,
with Euclidean nodal metric. Its active-branch stiffness is k times an orthogonal
projector, hence eigenvalues at most k, independent of exact duplicated rows.
This metric does not define a mesh-independent continuum model or a 6D/ABD
contact law. Friction, moving geometry and physical history evolution remain
unresolved. Check duplicate invariance and projection KKT residuals. Compare
with independent native rows only as a diagnostic, never as matched objectives
or a completed vibration fix. No trajectory or Franka acceptance follows.
