# Articulated initial iterate experiment

2026-10-06: isolated diagnostic supporting the user's fixed20×5 Franka repair. Not a production default or a change to joint equations.

After the existing independent body prediction, construct a joint-compatible trial guess on the Franka directed tree. Use accepted joint coordinate plus dt times accepted joint velocity, starting at the predicted/static root. Propagate the existing local joint frames with revolute/prismatic/fixed forward kinematics. Keep the original inertial target, physical prior, anchor, forces, AL history and controls unchanged. Publish through the existing prediction/DAT flow. No commanded poses or new iterations. Only the transient initial guess changes.

Prototype lives under results/franka-cloth-20261006/stability. Validate joint residuals and predicted coordinates independently, preserve original inertial arrays, then require the full20×5 scenario gates. A failed diagnostic must not become the production path.

## Coupled articulation preconditioner diagnostic

The prediction-only prototypes do not pass and are not promoted. A separate diagnostic retains the original initializer and forms a coupled body preconditioner from already assembled6×6 body diagonals and joint off-diagonal JᵀWJ blocks. The soft preconditioner remains the existing3×3 block Jacobi. No material/contact cross operator is removed from A. Use the existing RF seed plus4 ordinary matrix actions (5 total), resetting history each physical step. Reconstruct/factor the small body preconditioner inFP64 in this diagnostic; vectors, actions and scalar recurrence remainFP32. This is an independent correctness/benefit experiment, not a production throughput implementation. No accepted pose override or constraint/force law change. Validate before adoption; failures remain in results.


Final status2026-10-06: full20×5 grasp gates failed. The experimental predictor/preconditioner/tangent is not installed in the retained runtime. Source prototypes and failed reports remain in results/franka-cloth-20261006 for evidence, not a supported fallback.
