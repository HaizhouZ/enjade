# Trial Line Search Production Interface

Trial line search is on by default. Set `SolverSettings(linesearch=False)` to disable it. Worlds containing MPM or rods and fluid-only worlds skip the trial search. For soft reference-area contact and unsupported 6D rigid scenes, binding warns and disables search for that world. Inspect `sim.effective_pcg_options` for the resolved settings. Direct cloth training requires an explicit opt-out.

Unified `TrialLineSearch` runs after PCG and before publishing trial or contact history, scaling the PCG displacement once after selection without modifying force laws, DAT, RF history, or iteration budgets.

The trial evaluation and final reduction use a fixed CUDA Graph topology.
Concurrent endpoint replay computes the valid logical tile range on the
device. Grid size limits worker concurrency only and never truncates contact
rows. Rebuild the native line-search module and manifest together with the
Python binding when upgrading.

## Current Endpoint-Work Line Search

Contact geometry, compliance, and history are frozen per outer. The local path prepares each contact once (reading corner IDs and weights directly from the current response assembly packet and skipping zero-weight corners) and reuses it across nine halving step sizes from `1` down to `1/256`.

Let $d$ be the PCG direction, $b$ the right-hand side, and $r = b - Ad$. Work values divided by positive step size are compared. The quadratic model is $-d^T b + \alpha d^T (b - r) / 2$. The assembled contact quadratic model (using the actual assembled full relative-direction Gram, including zero-intercept non-zero-curvature rows in FB/min-map) is subtracted and replaced by the negative inner product of candidate-endpoint normal, friction, and damping forces with the relative displacement. ABD orthogonality potentials add quadratic-to-quartic differences, and joints/drives add actual residual-change differences relative to the Gauss-Newton quadratic model (see [Affine Body Dynamics Math](../math/affine-body-dynamics.md)). Contact work is path-dependent and does not guarantee decrease of a global potential energy.

The initial slope $-d^T b$ must be finite and negative. Select the largest finite step size satisfying the Armijo condition (coefficient `1e-4`), or zero if none passes. The first five statistics entries record step size, initial slope, accepted work, full-step work, and candidate count; the last three record call count, backtrack count, and non-zero-slope rejection count.

## Integral Option

On mesh paths with `linesearch=True, linesearch_method="integral"`, 4/8-point Gauss quadrature is evaluated over the same nine candidate step sizes. Among candidates passing both the quadrature error check and the Armijo condition, the one with minimum estimated work is selected; if none passes, zero is returned. When historical normal force is zero and depth is non-positive across the entire trial segment, FB and min-map projected forces are zero (skipping the work integral while retaining assembled linear/quadratic terms). For full criteria, see [Timestep and Line Search](../math/runtime.md); implementation is in `accepts_work` and `_finish` in `solver/linesearch/soft_linesearch.py`.

## Hybrid Rigid-Soft & ABD Scope

Dynamic rigid-soft hybrids, pure 6D rigid mesh scenes, and ABD scenes share the frozen local directional model: all soft and rigid DOFs use a single common step size, with `J d` computed directly from the trial pose/affine increment and local contact points without publishing per-candidate geometry. ABD evaluates along the actual affine increment rather than the 6D exponential rotation path. Reference-area and dependent mesh surfaces are explicitly rejected.

## Dedicated 6D Finite-Rotation Rigid Path

For single-world floating revolute-joint trees rooted at body 0 (2–32 dynamic rigid bodies, up to 64 sphere/capsule plane routes, `num_bodies + num_joints + 3 * num_routes <= 256`, single plane, no soft bodies/mesh/self-contact/area-normalization/PD/effort), a single GPU block evaluates up to 16 halving step sizes along the world left-multiplied exponential rotation path:

- Inertial terms compute the stable energy difference directly.
- Joint terms reuse assembled `response = -lambda - k * C0` and compute `deltaC * (-response + 0.5 * k * deltaC)`.
- Plane contacts use 4/8-point Gauss quadrature with error estimate `e`, requiring `W8 + e <= 1e-4 * a * W'(0)` and `e <= 0.01 * max(-W8, 1e-14)`.
- Encountering non-zero `effort`/`kp`/`kd` sets a solver diagnostic and rejects the displacement.

## Multi-World Execution

Each world runs as an independent contiguous BSR batch with its own merit partial sums, step size, and statistics; cross-world step-size reduction or shared mutable workspaces are forbidden. Under `batch_execution="concurrent"`, worlds advance on independent GPU streams and synchronize only at frame boundaries inside captured graphs.
