"""Mixed soft/free/tree updates equal serial composition and survive graph replay."""

# ruff: noqa: E402
import sys

sys.path[:0] = ["src", "tests/robot"]

import numpy as np

from check_gripper import model as gripper
from vertex_lab.model.model import cloth
from vertex_lab.solver.dual_state_local_pcg import install_dual_state_local_pcg
from vertex_lab.solver.runtime import Simulation


def main():
    robot = gripper()
    model = cloth(3, height=1.0, ground=False)
    model = model.with_bodies(robot.bodies).with_joints(robot.joints)
    model.contact.capacity = 2048
    sim = Simulation([model], dt=1 / 120, sweeps=3, cache_capacity=4096)
    install_dual_state_local_pcg(sim, 5)
    batch = sim.runtime_batches[0]
    owner, bodies = batch.nonlocal_step, batch.rigid_bodies
    assert bodies.soft_n > 0 and bodies.joints.count == 3
    sim.step()
    rng = np.random.default_rng(941)
    for array in (owner.soft_state.displacement, bodies.pcg.displacement):
        array[:] = rng.normal(0, 1e-5, array.shape).astype(np.float32)
    tensors = [
        owner.q,
        owner.trial,
        owner.anchor,
        owner.soft_state.displacement,
        owner.soft_state.factors,
        owner.soft_state.aligned,
        owner.soft_state.scalars,
        owner.soft_state.velocity,
        *[
            getattr(bodies, name)
            for name in (
                "prior",
                "trial",
                "anchor",
                "committed",
                "velocity",
                "rdot",
                "motion",
                "factor",
            )
        ],
    ]
    initial = [tensor.clone() for tensor in tensors]
    for mode, body_mode in (
        ("trial_step", "trial"),
        ("anchor_bind", "motion"),
        ("anchor_accept", "anchor"),
        ("commit", "commit"),
    ):
        for tensor, saved in zip(tensors, initial):
            tensor.copy_(saved)
        owner.state(mode)
        bodies.state(body_mode)
        if mode == "trial_step":
            bodies.publish(bodies.trial, owner.trial)
        elif mode == "anchor_bind":
            bodies.publish(bodies.anchor, owner.anchor, curve=True)
        elif mode == "anchor_accept":
            bodies.publish(bodies.anchor, owner.anchor)
        expected = [tensor.numpy() for tensor in tensors]
        for tensor, saved in zip(tensors, initial):
            tensor.copy_(saved)
        owner.transition(mode)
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
