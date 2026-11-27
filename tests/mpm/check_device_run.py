"""MPM initialization and complete device-owned execution, with host reads sealed."""

# ruff: noqa: E402
from contextlib import ExitStack
from functools import partial
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

sys.path[:0] = [
    str(Path(__file__).resolve().parents[2] / name)
    for name in ("src", "examples", "tests/performance")
]
from check_device_run import forbidden, sealed_launch
from vertex_lab.common import runtime as gpu
from vertex_lab.model.particles import (
    MPMAlgo,
    MPMMaterial,
    MPMLiquid,
    MPMSand,
    MPMSettings,
)
from vertex_lab.model.scene import Model, ContactSettings
from vertex_lab.common.fields import Field
from vertex_lab.model.body_model import BodyModel
from vertex_lab.solver.runtime import Simulation
import trimesh


def make_scene():
    settings = MPMSettings(nodes=13, spacing=0.05, sweeps=2, boundary=1)
    positions = (np.indices((4, 4, 4)).reshape(3, -1).T + 0.5) * 0.025 + [0.25, 0.25, 0.3]
    mpm = MPMAlgo(positions, 0.025**3, settings=settings)
    surface = trimesh.creation.box(extents=[0.1, 0.1, 0.1])
    surface.apply_translation([0.3, 0.3, 0.35])
    obstacle = trimesh.creation.box(extents=[0.5, 0.5, 0.05])
    inertia = np.diag([(0.5**2 + 0.05**2) / 12] * 2 + [(0.5**2 + 0.5**2) / 12])
    body = BodyModel(
        obstacle.vertices, obstacle.faces, 1.0, inertia, mode="static",
        translation=np.array([0.3, 0.3, 0.15]), name="rigid_slab",
    )
    model = Model.mesh([], bodies=[body], contact=ContactSettings())
    model.add_mpm(mpm, surface.vertices, surface.faces)
    return Simulation([model], dt=settings.dt, sweeps=2), mpm


def check_initialization():
    settings = MPMSettings(nodes=8, spacing=0.1)
    for material in (MPMMaterial(), MPMLiquid(), MPMSand()):
        sim = MPMAlgo(
            [[0.3, 0.3, 0.3], [0.4, 0.3, 0.3]],
            [0.001, 0.002],
            material=material,
            settings=settings,
        )
        if isinstance(material, MPMLiquid):
            mu, lam = 0, material.bulk_modulus
        else:
            mu = material.young / (2 * (1 + material.poisson))
            lam = (
                material.young
                * material.poisson
                / ((1 + material.poisson) * (1 - 2 * material.poisson))
            )
        angle = material.friction_angle if isinstance(material, MPMSand) else 0
        sine = np.sin(np.deg2rad(angle))
        alpha = np.sqrt(2 / 3) * 2 * sine / (3 - sine)
        expected = [mu, lam, alpha, material.density * settings.spacing**3 / 8]
        np.testing.assert_allclose(sim.parameters.numpy(), expected, rtol=1e-7)
        np.testing.assert_allclose(
            sim.mass.numpy(), np.array([0.001, 0.002]) * material.density
        )
        np.testing.assert_array_equal(sim.F.numpy(), np.tile(np.eye(3).ravel(), (2, 1)))
        np.testing.assert_array_equal(sim.G.numpy(), 0)
        if sim.is_plastic:
            sim.F.copy_(np.tile(np.diag([0.9, 1.1, 1.2]).ravel(), (2, 1)))
            sim.plastic_volume.fill_(1.3)
            np.testing.assert_allclose(
                sim.snapshot()["J"], 0.9 * 1.1 * 1.2 * 1.3, rtol=1e-6
            )
    for position, volume in (
        ([np.nan, 0.3, 0.3], 0.001),
        ([0, 0.3, 0.3], 0.001),
        ([0.3] * 3, -1),
    ):
        try:
            MPMAlgo([position], volume, settings=settings)
        except ValueError:
            pass
        else:
            raise AssertionError("Invalid particle input accepted")
    print(
        "PASS GPU material coefficients, initial mass/state, determinant and validation",
        flush=True,
    )


def check_surface_boundary_flags():
    """Embedding vertices are free exactly when a weighted node is free."""
    for boundary in (1, 5):
        sim, mpm = make_scene()
        solver = sim.solvers[0]
        assembly = solver.assembly
        arguments = list(assembly.call_grid_state_false.args)
        arguments[4] = boundary
        assembly.call_grid_state_false = partial(assembly.call_grid_state, *arguments)
        for stage in (*assembly.transfer_in[:-1], assembly.begin):
            stage()

        ids = mpm.embedding_state.ids.numpy()
        weights = mpm.embedding_state.weights.numpy()
        mass = mpm.grid_mass.numpy()
        nodes = mpm.settings.nodes
        coords = np.stack((ids // nodes**2, ids // nodes % nodes, ids % nodes), axis=-1)
        free = ((coords >= boundary) & (coords < nodes - boundary)).all(axis=-1)
        expected = ((weights != 0) & free & (mass[ids] > 0)).any(axis=1)
        integers = solver.integration.integers.numpy()[0]
        start = int(integers[Field.particle_flags]) + len(assembly.grid.grid_ids)
        actual = integers[start : start + len(ids)] != 0
        np.testing.assert_array_equal(actual, expected)
        if boundary == 5:
            assert actual.any() and (~actual).any()
    print("PASS MPM embedded surface flags for free and fixed boundary nodes", flush=True)


def main():
    check_initialization()
    check_surface_boundary_flags()
    reference, reference_mpm = make_scene()
    reference.enable_graph()
    for _ in range(8):
        reference.step()
    expected = [
        value.numpy() for value in (reference_mpm.x, reference_mpm.v, reference_mpm.F, reference_mpm.G)
    ]
    sim, mpm = make_scene()
    initial = [value.numpy() for value in (mpm.x, mpm.v, mpm.F, mpm.G)]
    run = sim.capture_run(record=8)
    for value, old in zip((mpm.x, mpm.v, mpm.F, mpm.G), initial):
        np.testing.assert_array_equal(value.numpy(), old)
    with ExitStack() as stack:
        for owner, name in (
            (Simulation, "step"),
        ):
            stack.enter_context(patch.object(owner, name, forbidden))
        sealed_launch(run, 3)
        sealed_launch(run, 5)
    assert run.result() == dict(completed=8, remaining=0, error=0, failed_frame=0)
    assert mpm.steps == 8
    # Compare the physical effect over one step. Particle
    # transfer and contact scatter use floating-point atomic reductions; raw G
    # has units 1/s, whereas dt*G is the dimensionless deformation increment.
    for index, (value, old) in enumerate(zip((mpm.x, mpm.v, mpm.F, mpm.G), expected)):
        scale = mpm.settings.dt if index in (1, 3) else 1.0
        tolerance = 2e-6 if index in (0, 1) else 2e-5
        np.testing.assert_allclose(
            value.numpy() * scale, old * scale, rtol=2e-4, atol=tolerance
        )
    sealed_launch(run, 1)
    assert run.result() == dict(completed=8, remaining=1, error=64, failed_frame=9)
    producer, consumer = gpu.Stream(), gpu.Stream()
    sim.reset()
    run = sim.capture_run()
    with gpu.stream(producer):
        sealed_launch(run, 12)
    with gpu.stream(consumer):
        sim.reset()
        for value, old in zip((mpm.x, mpm.v, mpm.F, mpm.G), initial):
            np.testing.assert_array_equal(value.numpy(), old)
        restarted = sim.capture_run()
        sealed_launch(restarted, 8)
        assert restarted.result()["completed"] == 8
        np.testing.assert_allclose(mpm.x.numpy(), expected[0], rtol=2e-4, atol=2e-6)
    failed, failed_mpm = make_scene()
    failure_run = failed.capture_run()
    failed_mpm.F.fill_(float("nan"))
    sealed_launch(failure_run, 3)
    status = failure_run.result()
    assert (
        status["error"] and status["completed"] == 0 and status["failed_frame"] == 1
    ), status
    sealed_launch(failure_run, 3)
    assert failure_run.result()["completed"] == 0
    print(
        "PASS sealed multi-step MPM, continuation, capture restoration, capacity and device failure stop",
        flush=True,
    )


if __name__ == "__main__":
    main()
