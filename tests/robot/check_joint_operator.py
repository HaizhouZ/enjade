"""Maximal BSR includes joint diagonal, parent/child coupling and RHS."""

# ruff: noqa: E402
import sys

sys.path[:0] = ["src", "tests/robot", "tests/performance"]
import numpy as np
from check_chain import model as chain_model
from check_bsr_only import matrix
from vertex_lab.common import runtime as gpu
from vertex_lab.model.joint_model import JointModel, joint_geometry
from vertex_lab.model.model import Model
from vertex_lab.solver.runtime import Simulation
from vertex_lab.solver.dual_state_local_pcg import install_dual_state_local_pcg


def check(reverse):
    model = chain_model()
    if reverse:
        model.bodies.reverse()
        for joint in model.joints:
            if joint.parent >= 0:
                joint.parent = 1 - joint.parent
            joint.child = 1 - joint.child
    # Two edges between the same bodies must both contribute to the BSR block.
    parent, child = (1, 0) if reverse else (0, 1)
    model = Model.mesh([], bodies=model.bodies).with_joints(
        [
            *model.joints,
            JointModel(
                parent,
                child,
                "ball",
                parent_position=[0.1, 0, 0],
                child_position=[-0.1, 0, 0],
            ),
        ]
    )
    sim = Simulation(
        [model], dt=1 / 120, sweeps=20, gravity=(0, 0, 0), cache_capacity=4096
    )
    install_dual_state_local_pcg(sim, 5, residual_forwarding=True)
    batch = sim.runtime_batches[0]
    bodies = batch.rigid_bodies
    joints, pcg = bodies.joints, bodies.pcg
    bodies.state("begin")
    rng = np.random.default_rng(24)
    multipliers = rng.normal(size=joints.multiplier.shape).astype(np.float32)
    joints.multiplier.copy_(gpu.tensor(multipliers))
    for index in range(2):
        sim.worlds[0].set_joint_control(index, target=0.1, velocity=-0.02, effort=0.3)
    poses = bodies.trial.numpy()[0]
    controls = joints.control.numpy()[0]
    prior = joints.values.numpy()[0, :, 1]
    expected = np.zeros((12, 12))
    rhs = np.zeros(12)
    for body, definition in enumerate(model.bodies):
        start = 6 * body
        expected[start : start + 3, start : start + 3] = (
            np.eye(3) * definition.mass / sim.dt**2
        )
        expected[start + 3 : start + 6, start + 3 : start + 6] = (
            definition.inertia / sim.dt**2
        )
    for index, definition in enumerate(model.joints):
        c, jacobian, q, drive = joint_geometry(definition, poses)
        rows = np.vstack([jacobian, drive])
        target, velocity, effort, kp, kd = controls[index]
        weights = np.r_[np.full(12, definition.stiffness), kp + kd / sim.dt]
        forces = np.r_[
            -multipliers[0, index] - definition.stiffness * c,
            effort - kp * (q - target) - kd * ((q - prior[index]) / sim.dt - velocity),
        ]
        global_rows = np.zeros((13, 12))
        for side, body in enumerate((definition.parent, definition.child)):
            if body >= 0:
                global_rows[:, 6 * body : 6 * body + 6] += rows[
                    :, 6 * side : 6 * side + 6
                ]
        expected += global_rows.T @ (weights[:, None] * global_rows)
        rhs += global_rows.T @ forces
    bodies.initialize()
    pcg.local.contact_response_ready = True
    pcg.initialize()
    actual, _, _ = matrix(pcg)
    actual_rhs = pcg.workspace.rhs.numpy()
    np.testing.assert_allclose(actual, expected, rtol=3e-5, atol=0.03)
    np.testing.assert_allclose(actual_rhs, rhs, rtol=3e-5, atol=0.003)
    direction = rng.normal(size=12)
    np.testing.assert_allclose(
        actual @ direction, expected @ direction, rtol=3e-5, atol=0.03
    )
    np.testing.assert_allclose(actual, actual.T, rtol=0, atol=1e-6)
    assert np.linalg.norm(actual[:6, 6:]) > 1
    print(
        dict(
            reverse=reverse,
            matrix_max_abs=float(abs(actual - expected).max()),
            rhs_max_abs=float(abs(actual_rhs - rhs).max()),
        )
    )


if __name__ == "__main__":
    check(False)
    check(True)
