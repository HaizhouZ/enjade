"""Maximal BSR includes joint diagonal, parent/child coupling and RHS."""

# ruff: noqa: E402
import sys

sys.path[:0] = ["src", "tests/robot", "tests/performance"]
import numpy as np
from check_bsr_only import matrix
from check_chain import model as chain_model

from enjade.common import runtime as gpu
from enjade.model.data import BodyPhase
from enjade.model.joints import JointModel
from enjade.model.scene import Model
from enjade.solver.runtime import SolverSettings
from enjade.solver.runtime import Simulation, SimulationCfg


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
        model, cfg=SimulationCfg(dt=1 / 120, sweeps=20, gravity=(0, 0, 0)), cache_capacity=4096
    )
    sim.solver_options = SolverSettings(inner=5, residual_forwarding=True)
    owner = sim.solvers[0]
    bodies = owner.body_transition
    joints, pcg = owner.joint.data, owner.pcg
    owner.joint.begin()
    bodies.states[BodyPhase.BEGIN.value]()
    rng = np.random.default_rng(24)
    multipliers = rng.normal(size=joints.multiplier.shape).astype(np.float32)
    joints.multiplier.copy_(gpu.tensor(multipliers))
    for index in range(2):
        sim.worlds[0].set_joint_control(index, target=0.1, velocity=-0.02, effort=0.3)
    poses = bodies.data.trial.numpy()[0]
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
        c, jacobian, q, drive = definition.joint_geometry(poses)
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
    pcg.initialize()
    owner.joint.prepare()
    bodies.initialize()
    for stage in owner.assembly.refresh:
        stage()
    owner.assembly()
    actual, _, _ = matrix(pcg)
    actual_rhs = owner.assembly.data.rhs.numpy()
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


def check_sparse_support():
    chain = chain_model()
    model = Model.mesh([], bodies=[*chain.bodies, chain_model().bodies[0]]).with_joints(
        chain.joints
    )
    model.contact.self_contact = False
    sim = Simulation(model, cfg=SimulationCfg(dt=1 / 120, sweeps=3, gravity=(0, 0, 0)))
    sim.step()
    pcg = sim.solvers[0].pcg
    rows = pcg.assembly.rows.numpy()
    columns = pcg.assembly.metadata.numpy()[:, 0]
    for row in range(6):
        np.testing.assert_array_equal(
            columns[rows[4 * row] : rows[4 * row + 1]],
            [0, 1, 2, 3] if row < 4 else [4, 5],
        )
    assert pcg.blocks == 1
    assert not pcg.assembly.diagnostic.numpy().any()
    print("joint support: disconnected body omitted; one unified partition")


if __name__ == "__main__":
    check(False)
    check(True)
    check_sparse_support()
