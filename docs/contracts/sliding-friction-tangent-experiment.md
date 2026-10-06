# Sliding friction tangent experiment

Isolated2026-10-06 diagnostic for the user's fixed20×5 Franka requirement; not yet production-approved. Preserve every projected contact force, AL history, episode, DAT transition and all physical inputs.

Current mesh and plane contact tangents retain full k in tangential directions even after Coulomb saturation. For active normal contact define s=min(1, mu*fn/|lambda_t-k*slip_t|), with s=1 for zero trial tangent and s=0 when mu=0. Replace tangential coefficient k by k*s. Preserve normal coefficient k (episode*k for mesh), existing active gates and damping. In the shared alpha*I+beta*n*n^T representation set alpha=episode*k*s, beta=episode*k-alpha plus original normal damping. Plane retains its existing zero-force curvature gate.

This is the isotropic PSD upper bound on the fixed-normal-load projected tangential Jacobian: sticking k*P_t; sliding k*s*(P_t-u*u^T) is bounded by k*s*P_t. It does not introduce a friction parameter, change the force, or claim the full nonsymmetric derivative including fn variation. Keep the five response channels and existing launch/data paths.

Require force invariance, unchanged normal curvature, sticking/frictionless limits, PSD/upper-bound tests and diagonal/action agreement, then the unchanged full20×5 scenario. Do not promote if it fails; preserve original source for exact restoration.


Final status2026-10-06: full20×5 grasp gates failed. The experimental predictor/preconditioner/tangent is not installed in the retained runtime. Source prototypes and failed reports remain in results/franka-cloth-20261006 for evidence, not a supported fallback.
