# ruff: noqa: E402
import sys

sys.path[:0] = ["src", "tests/motosim"]
import numpy as np
from scenes import build
from vertex_lab.common.fields import Field
from vertex_lab.solver.runtime import Simulation, SolverSettings

for affine in (False, True):
    model, meta = build("cloth_ground_box")
    sim = Simulation(
        [model],
        dt=meta["dt"],
        sweeps=1,
        cache_capacity=262144,
        solver_options=SolverSettings(inner=5, affine_bodies=affine),
    )
    owner, world = sim.solvers[0], sim.worlds[0]
    n = model.soft_vertex_count
    old = world.positions().copy()
    body = owner.body_transition.data
    body_old = body.committed.numpy().copy()
    owner.integration.anchor.copy_(owner.integration.positions)
    owner.assembly.data.diagnostic.zero_()
    for stage in owner.complete.prediction:
        stage()
    if owner.local.call_prior is not None:
        owner.local.call_prior()
    for stage in owner.body_transition.trial_calls:
        stage()
    owner.plane.data.counts.zero_()
    owner.complete.prediction_complete()
    owner.integration.trial.copy_(owner.integration.positions)
    initial = owner.integration.trial.numpy()[0]
    anchor = owner.integration.anchor.numpy()[0]
    np.testing.assert_array_equal(anchor[:n], old[:n])
    if affine:
        np.testing.assert_array_equal(body.trial.numpy(), body.inertia.numpy())
    else:
        np.testing.assert_array_equal(body.trial.numpy(), body_old)
    np.testing.assert_array_equal(body.anchor.numpy(), body_old)
    offsets = owner.integration.integers.numpy()[0]
    values = owner.integration.scalars.numpy()[0]
    target = values[offsets[Field.inertia] : offsets[Field.inertia] + 3 * n].reshape(
        n, 3
    )
    np.testing.assert_allclose(initial[:n], target, rtol=0, atol=1e-8)
    expected = old[:n].copy()
    expected[:, 2] -= 9.81 * meta["dt"] ** 2
    np.testing.assert_allclose(target, expected, rtol=1e-6, atol=1e-9)
    rigid_target = body.inertia.numpy()[0, 0, :3]
    expected_body = body_old[0, 0, :3].copy()
    expected_body[2] -= 9.81 * meta["dt"] ** 2
    np.testing.assert_allclose(rigid_target, expected_body, rtol=1e-6, atol=1e-9)
    print(
        "PASS",
        "ABD" if affine else "6D",
        "soft",
        n,
        "target dz",
        float(target[0, 2] - old[0, 2]),
        "body dz",
        float(rigid_target[2] - body_old[0, 0, 2]),
        flush=True,
    )

# Prescribed soft and kinematic rigid targets still initialize trial at targets.
from vertex_lab.common import runtime as gpu
from vertex_lab.model.body_model import BodyMode

model, meta = build("cloth_ground_box")
flags = model.data.particle_flags.numpy()
flags[0] = 0
model.data.particle_flags = gpu.tensor(flags)
model.bodies[0].mode = BodyMode.KINEMATIC
for affine in (False, True):
    sim = Simulation(
        [model],
        dt=meta["dt"],
        sweeps=1,
        cache_capacity=262144,
        solver_options=SolverSettings(inner=5, affine_bodies=affine),
    )
    owner, world = sim.solvers[0], sim.worlds[0]
    old = world.positions().copy()
    target = old.copy()
    target[0, 0] += 0.001
    world.set_targets(target)
    body = owner.body_transition.data
    body_old = body.committed.numpy().copy()
    world.set_body_target(0, (0.003, 0.002, 0.03), (1, 0, 0, 0))
    owner.integration.anchor.copy_(owner.integration.positions)
    owner.assembly.data.diagnostic.zero_()
    for stage in owner.complete.prediction:
        stage()
    for stage in owner.body_transition.trial_calls:
        stage()
    owner.complete.prediction_complete()
    owner.integration.trial.copy_(owner.integration.positions)
    np.testing.assert_allclose(
        owner.integration.trial.numpy()[0, 0], target[0], rtol=0, atol=1e-8
    )
    np.testing.assert_array_equal(owner.integration.anchor.numpy()[0, 0], old[0])
    np.testing.assert_allclose(
        body.trial.numpy()[0, 0, :3], [0.003, 0.002, 0.03], atol=1e-8
    )
    np.testing.assert_array_equal(body.anchor.numpy(), body_old)
    print("PASS prescribed targets", "ABD" if affine else "6D", flush=True)
