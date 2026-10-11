# Analytic plane contact and initial iterate

The native direct plane component owns per-vertex activation, normal/tangential multipliers, stiffness and prior depth. The projected unilateral force, Coulomb clamp, activity-gated curvature and AL history law remain unchanged. The attempted constant zero-force curvature is rejected; it is not a production contact law.

The dual-state caller may use a plane-aware initial iterate at physical-step prediction publication:

1. The ordinary predictor first saves physical prior and the full inertial target, including velocity, gravity and external force.
2. For each collision-eligible dynamic, positive-mass soft vertex, start from that proposed position. In fixed model plane order, minimize the independent normal inertial-plus-initial-penalty quadratic if the proposal lies inside the plane's contact radius. Leave its tangential coordinates unchanged. Use the configured initial plane stiffness, not an accumulated multiplier or contact-force clamp.
3. This updates only the starting position. It does not change physical prior, inertia, velocity, forces, targets or contact history. It is not a converged coupled contact solution, nor a projection imposed on later PCG steps. Fixed vertices and rigid proxies are untouched.
4. Continue normal history refresh and DAT of the actual resulting trial-anchor proposal. Every outer retains the ordinary PCG/AL/DAT lifecycle. Native VBD prediction is unchanged.

Authorized by the2026-10-06 request to repair unstable low-budget Franka cloth. Implement within the existing prediction publication; no added launches, per-outer passes, global reductions or arrays. With no planes, there is no correction. Unit normals and positive initial stiffness use the existing model validation. Verify the independent scalar minimizer, inactive normal branch, unchanged tangential/prior/inertial/fixed/rigid state, native VBD behavior and complete mixed-scene motion.

Volume-interior exclusion follows [contact storage](contact-storage.md). Interior
DOFs keep their physical predictor/material solve but neither analytic-plane
force/AL activation nor plane DAT bounds apply to them.
