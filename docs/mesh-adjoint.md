# Experimental mesh adjoint

Install the optional `adjoint` dependencies in a CUDA PyTorch environment with
Triton. The existing EnJade PCG kernel uses its native AOT library. Triton
compiles the packing kernels and contact pullback on first use. Import the
module only when requesting gradients.

## One step

```python
import torch
from enjade.solver.adjoint import MeshAdjoint

adj = MeshAdjoint(sim, world=0, inner=5)
sim.step()
# An example loss is the mean z coordinate of the free cloth vertices.
dq = torch.zeros(adj.shape, dtype=torch.float32, device=adj.device)
dq[:n_cloth, 2] = 1 / n_cloth
grad = adj.vjp(dq)
adj.check()
plate_gradient = grad.target[plate_indices, 2].sum()
```

Supply loss gradients explicitly. The optional second argument to `vjp` is the
output velocity gradient. Inputs and outputs use storage order, in rows of
three floats. Soft vertices come first, followed by four rows per body
(translation, then the three columns of its linear map). For a 6D rigid body
these columns are the committed rotation R, with velocity columns Rdot.
The angular seed is the sum of R[:,j] × g[:,j] over columns. The 6D solve
returns translation and a world rotation increment, lifted back to column
increments via δθ × R[:,j]. The API returns
gradients for prior position, prior velocity, applied force and prescribed
target. For a body only the translation row of force corresponds to a force
input. Targets are for separate prescribed mesh colliders. The operator does
not include elastic attachment or joint contributions to prescribed targets.

Read a live assembly only after a successful step or a completed device window
(`run.result()`), before any reset, state edit or next launch. Each world
needs its own adjoint. A window retains only its last assembly. Recreate the
adjoint after a solver rebuild. The backward scratch is independent of the
forward, including residual history and body directions.

## Multiple steps

```python
frames = []
for _ in range(4):
    sim.step()
    frames.append(adj.snapshot())
adj.check()
dv = torch.zeros_like(dq)
controls = []
for frame in reversed(frames):
    grad = frame.vjp(dq, dv)
    controls.append(grad.target)
    dq, dv = grad.position, grad.velocity
adj.check()
controls.reverse()
```

This example seeds a terminal loss. Add any intermediate loss seeds before
the corresponding VJP. Snapshots share scratch and must be consumed serially.
A snapshot stores only live BSR intervals, preconditioner and soft diagonal,
the body basis when present, and mesh contact packets. Automatic sizing
synchronizes once per snapshot. For repeated windows, reserve each slot with
`adj.snapshot(capacity=(max_blocks, max_contacts))` after a completed step.
Call `slot.refresh()` after subsequent steps to overwrite that slot. Include
retained zero-force rows in the contact capacity. Do not overwrite a slot
until its reverse contribution has been consumed. Call `adj.check()` at
window boundaries. Capacity overflow or a PCG diagnostic invalidates the
window. Recreate the adjoint and replay with adequate capacity after failure.

## Approximation and limits

The last trial system H includes the existing positive tangent approximations.
Solve H a = dq + dv/dt with a fixed number of zero-start block-Jacobi PCG
updates and no residual forwarding. Map the affine seed with the transpose
of the solve basis and map the solution back to physical coordinates.
For mass M, the inertial prior terms are M a / dt² and M a / dt. Velocity
commit adds −dv/dt to the prior position gradient.

The VT/EE pullback uses the last force recovery packets. For each row it
applies −Jᵀ K J a to prescribed targets and returns the tangential part with
opposite sign to old positions. This recovers coupling that is absent from
the eliminated prescribed columns. The computation freezes witnesses,
contact response, multiplier updates, damping history, line search, and DAT
branches. It treats the final acceptance as identity. It omits explicit
material and joint history derivatives, plane history, and parameter gradients.
This path supports mesh FEM, 6D rigid bodies and 12D affine bodies.
Analytic contacts reuse per-corner body-local witnesses from contact history.
The live analytic VJP synchronizes for the contact count. Use reserved
snapshots on hot paths. Regression coverage includes dynamic sphere pairs,
rigid rotation and cloth against a moving box. MPM remains unsupported. Short PCG solves are approximate and need not be
linear in the seed. Check the actual objective against finite differences,
especially near slip, contact changes, or truncated motion.

See [the sandwich protocol](../experiments/contact/README.md#sandwich-adjoint)
for the gradient and timing check.

## Sampled joint drives

For a trajectory of scalar revolute or prismatic joints between rigid or affine bodies,
use `enjade.solver.joint_adjoint.SampledDriveAdjoint`. Pass the live adjoint,
model joints and recorded physical body poses including the initial pose,
with shape (T+1, B, 12) for ABD or (T+1, B, 7) for 6D (xyz, wxyz). Each step uses the drive row evaluated at the
committed pose. Supply all frames in reverse order, adding objective seeds
before each call.

```python
pd = SampledDriveAdjoint(adj, model.joints, poses)
effort = dq.new_empty((len(frames), len(model.joints)))
for i in range(len(frames), 0, -1):
    dq, dv, effort[i - 1] = pd.vjp(frames[i - 1], i, dq, dv)
adj.check()
target_grad = pd.targets(effort)
```

The drive effort cotangent is J at the new pose times the physical adjoint.
The previous pose gets the transposed old drive row times kd/dt times that
cotangent. For recorded trajectories with velocity updates enabled, the new
target gets (kp + kd/dt) and the old target gets −kd/dt times the cotangent.
This assumes fixed model gains. Add any explicit command-dependent effort
derivatives separately. The Franka experiment includes the interior slope
of the independent finger preload ramps and freezes gravity compensation
and controller decisions. The drive rows are a dense host construction for
small robots. The full dynamics pullback remains approximate.
