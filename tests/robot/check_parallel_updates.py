"""Mixed soft/free/tree updates equal serial composition and survive graph replay."""

# ruff: noqa: E402
import sys

from enjade.model.data import BodyPhase, TransitionPhase

sys.path[:0] = ["src", "tests/robot"]

import numpy as np
from check_gripper import model as gripper

from enjade.model.scene import cloth
from enjade.solver.runtime import SolverSettings
from enjade.solver.runtime import Simulation, SimulationCfg


def main():
    robot = gripper()
    model = cloth(3, height=1.0, ground=False)
    model = model.with_bodies(robot.bodies).with_joints(robot.joints)
    model.contact.capacity = 2048
    sim = Simulation(model, cfg=SimulationCfg(dt=1 / 120, sweeps=3, solver=SolverSettings(inner=5)), cache_capacity=4096,
                     )
    batch = sim.runtime_batches[0]
    owner = sim.solvers[0]
    bodies = owner.body_transition
    state, rigid = owner.integration, owner.rigid_data
    assert bodies.soft_n > 0 and len(model.joints) == 3
    sim.step()
    rng = np.random.default_rng(941)
    for array in (state.displacement, owner.pcg.assembly.displacement):
        array[:] = rng.normal(0, 1e-5, array.shape).astype(np.float32)
    tensors = [
        state.positions, state.trial, state.anchor, state.displacement,
        state.factors, state.aligned, state.scalars, state.velocity,
        rigid.prior, rigid.trial, rigid.anchor, rigid.committed,
        rigid.velocity, rigid.rdot, rigid.motion, rigid.factor,
    ]
    initial = [tensor.clone() for tensor in tensors]
    for mode, body_mode, publish in (
        (TransitionPhase.TRIAL, BodyPhase.TRIAL, bodies.trial_calls),
        (TransitionPhase.ANCHOR_BIND, BodyPhase.MOTION, bodies.curve_calls),
        (TransitionPhase.ANCHOR_ACCEPT, BodyPhase.ANCHOR, bodies.anchor_calls),
        (TransitionPhase.COMMIT, BodyPhase.COMMIT, ()),
    ):
        for tensor, saved in zip(tensors, initial):
            tensor.copy_(saved)
        for stage in owner.states[mode]:
            stage()
        bodies.states[body_mode.value]()
        for stage in publish:
            stage()
        expected = [tensor.numpy() for tensor in tensors]
        for tensor, saved in zip(tensors, initial):
            tensor.copy_(saved)
        for stage in owner.transitions[mode]:
            stage()
        for index, (tensor, reference) in enumerate(zip(tensors, expected)):
            np.testing.assert_array_equal(
                tensor.numpy(), reference, err_msg=f"{mode}: {index}"
            )
    sim.reset()
    sim.enable_graph()
    for _ in range(20):
        sim.step()
    assert np.isfinite(sim.worlds[0].positions()).all()
    assert np.isfinite(sim.worlds[0].joint_snapshot()["anchor_residual"]).all()
    print(
        "PASS soft + free and jointed rigid bodies: parallel/serial equality and graph"
    )


if __name__ == "__main__":
    main()
