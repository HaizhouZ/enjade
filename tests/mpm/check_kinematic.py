"""GPU sampled joint FK against the original independent pose construction."""

# ruff: noqa: E402
import sys

sys.path[:0] = ["src", "examples"]
import numpy as np
from vertex_lab.common import runtime as gpu
from vertex_lab.model.control import KinematicJointTrajectory
from vertex_lab.model.body_model import rotation
from franka_pour import make_scene, body_targets

m, b, bodies, refs, _ = make_scene()
clock = gpu.zeros(4, dtype=gpu.int32)
controller = KinematicJointTrajectory(refs, steps_per_key=4).bind(b.simulation, clock)
for step in [0, 1, 16, 243, 517, 1039]:
    clock[1] = step
    controller.apply()
    alpha = (step % 4 + 1) / 4
    ref = refs[step // 4] + alpha * (refs[step // 4 + 1] - refs[step // 4])
    target = body_targets(bodies, b.world.model.joints, ref)
    actual = b.world.body_target.numpy()
    np.testing.assert_allclose(actual[:, :3], target[:, :3], atol=2e-6, rtol=0)
    for a, e in zip(actual[:, 3:], target[:, 3:]):
        np.testing.assert_allclose(rotation(a), rotation(e), atol=2e-6, rtol=0)
print("PASS GPU FK/interpolation vs independent CPU reference", flush=True)
# Restore root/child targets changed by the explicit control oracle.
b.world.body_target.copy_(b.world.body_pose)
run = m.capture_run(controller=KinematicJointTrajectory(refs, steps_per_key=4))
run.launch(8)
print(run.result(), flush=True)
assert m.status.item() == 0
