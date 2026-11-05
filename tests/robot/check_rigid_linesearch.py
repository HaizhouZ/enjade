"""Frozen-history work oracle, state ownership and graph replay for rigid search."""

# ruff: noqa: E402
import sys

from vertex_lab.solver.runtime import SolverSettings
from vertex_lab.model.data import TransitionPhase

sys.path.insert(0, "src")
import numpy as np

from vertex_lab.model.body_model import BodyModel
from vertex_lab.model.joints import JointModel
from vertex_lab.model.scene import Model
from vertex_lab.model.primitive import Primitive
from vertex_lab.solver.runtime import Simulation


def simulation():
    bodies = [
        BodyModel(
            [],
            [],
            1,
            np.eye(3) * 0.004,
            translation=[0.2 * i, 0, 0.12],
            velocity=[0.4, 0.2, -0.3],
            angular_velocity=[0.6, 0, 0],
            primitives=[Primitive.sphere(0.1)],
        )
        for i in range(2)
    ]
    model = Model.mesh([], bodies=bodies).with_joints(
        [JointModel(0, 1, parent_position=[0.1, 0, 0], child_position=[-0.1, 0, 0])]
    )
    model.planes = np.array([[0, 0, 1, 0]], np.float32)
    model.contact.self_contact = False
    model.contact.capacity = 128
    return Simulation([model], dt=0.05, sweeps=5, solver_options=SolverSettings(linesearch=True))


def audit(effort):
    sim = simulation()
    if effort:
        sim.worlds[0].set_joint_control(0, effort=effort)
    batch = sim.runtime_batches[0]
    owner = sim.solvers[0]
    body = owner.body_transition
    rigid = owner.rigid_data
    pcg = owner.pcg
    data = pcg.assembly
    search = owner.linesearch
    owner.linesearch = None
    original = owner.finish_outer
    accepted = []

    def finish():
        direction = data.displacement.numpy()
        frozen = [
            rigid.trial,
            rigid.prior,
            rigid.inertia,
            batch.joint_data.multiplier,
            batch.plane_data.state,
        ]
        saved = [x.numpy() for x in frozen]
        search()
        stats = search.stats.numpy()[0]
        for target, expected in zip(frozen, saved):
            np.testing.assert_array_equal(target.numpy(), expected)
        selected = data.displacement.numpy()
        np.testing.assert_array_equal(selected, direction * np.float32(stats[0]))
        diagnostic, status = data.diagnostic.numpy(), batch.integration.status.numpy()

        def reset():
            rigid.trial.copy_(saved[0])
            data.diagnostic.copy_(diagnostic)
            batch.integration.status.copy_(status)
            for stage in body.trial_calls:
                stage()

        def force(t):
            reset()
            data.displacement.copy_(direction * np.float32(t))
            for stage in owner.transitions[TransitionPhase.TRIAL]:
                stage()
            owner.joint.prepare()
            body.initialize()
            return -float(np.sum(data.residual.numpy().astype(float) * direction))

        slope = force(0)
        points, weights = np.polynomial.legendre.leggauss(32)
        work = sum(
            weight * force(t)
            for t, weight in zip((points + 1) * stats[0] / 2, weights * stats[0] / 2)
        )
        if stats[0] > 0:
            assert work <= 1e-4 * stats[0] * slope, (stats, work, slope)
            accepted.append(stats[0])
        # Only probes publish geometry. Restore their state before committing once.
        reset()
        body.initialize()
        data.diagnostic.copy_(diagnostic)
        data.displacement.copy_(selected)
        original()

    owner.finish_outer = finish
    for _ in range(5):
        sim.step()
    assert len(accepted) == 25
    return accepted


def graph():
    sim = simulation()
    search = sim.solvers[0].linesearch
    before = search.stats.numpy()
    run = sim.capture_run()
    np.testing.assert_array_equal(search.stats.numpy(), before)
    run.launch(5)
    result = run.result()
    assert result["completed"] == 5 and result["error"] == 0, result
    stats = search.stats.numpy()[0]
    assert stats[5] == 25 and stats[7] == 0, stats


if __name__ == "__main__":
    audit(0)
    audit(0.01)
    graph()
    print(
        "rigid line search: work oracle including joint effort, frozen state, and graph restoration passed"
    )
