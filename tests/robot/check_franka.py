# ruff: noqa: E402
"""Franka asset FK, mass, drive convention and gravity-feedforward checks."""

import sys

sys.path[:0] = ["src", "examples"]
import numpy as np  # noqa: E402
from franka_cloth import (  # noqa: E402
    ASSET,
    JOINT_NAMES,
    build,
    gravity_efforts,
    targets,
)

from vertex_lab.model.joints import JointModel  # noqa: E402
from vertex_lab.model.robot import load_urdf  # noqa: E402


def main():
    model, meta = build(grid=11)
    assert len(model.bodies) == 10 and len(model.joints) == 9
    assert model.bodies[0].mode == "static"
    assert all(b.mode == "dynamic" for b in model.bodies[1:])
    np.testing.assert_allclose(meta["cloth_mass_kg"], 0.37**2 * 0.16, atol=1e-10)
    pose = np.array([np.r_[b.translation, b.quaternion] for b in model.bodies])
    for joint, target in zip(model.joints, targets(0)):
        C, _, q, _ = JointModel.joint_geometry(joint, pose)
        assert abs(C).max() < 1e-6
        np.testing.assert_allclose(q, target, atol=1e-6)
    effort = gravity_efforts(model, pose)

    def potential(q):
        robot = load_urdf(ASSET, joint_positions=dict(zip(JOINT_NAMES, q)))
        return sum(9.81 * b.mass * float(b.translation[2]) for b in robot.bodies)

    for i in range(9):
        q = targets(0)
        delta = np.zeros(9)
        delta[i] = 1e-3
        derivative = (potential(q + delta) - potential(q - delta)) / (2e-3)
        np.testing.assert_allclose(effort[i], derivative, atol=2e-3, rtol=5e-4)
    print(
        "PASS Franka tree, initial FK, independent drives, cloth mass and gravity gradient"
    )


if __name__ == "__main__":
    main()
