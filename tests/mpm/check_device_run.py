"""MPM initialization and complete device-owned execution, with host reads sealed."""

# ruff: noqa: E402
from contextlib import ExitStack
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

sys.path[:0] = [
    str(Path(__file__).resolve().parents[2] / name)
    for name in ("src", "examples", "tests/performance")
]
from check_device_run import forbidden, sealed_launch
from mpm_lite_contact import make_scene
from vertex_lab.model.mpm_lite import (
    MPMLite,
    MPMMaterial,
    MPMLiquid,
    MPMSand,
    MPMSettings,
)


def check_initialization():
    settings = MPMSettings(nodes=8, spacing=0.1)
    for material in (MPMMaterial(), MPMLiquid(), MPMSand()):
        sim = MPMLite(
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
        if sim.plastic_volume is not None:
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
            MPMLite([position], volume, settings=settings)
        except ValueError:
            pass
        else:
            raise AssertionError("Invalid particle input accepted")
    print(
        "PASS GPU material coefficients, initial mass/state, determinant and validation",
        flush=True,
    )


def main():
    check_initialization()
    reference, _, _, _ = make_scene(sweeps=2)
    reference.enable_graph()
    reference.step(8)
    expected = [
        value.numpy() for value in (reference.x, reference.v, reference.F, reference.G)
    ]
    sim, bridge, _, _ = make_scene(sweeps=2)
    initial = [value.numpy() for value in (sim.x, sim.v, sim.F, sim.G)]
    run = sim.capture_run(record=8)
    for value, old in zip((sim.x, sim.v, sim.F, sim.G), initial):
        np.testing.assert_array_equal(value.numpy(), old)
    with ExitStack() as stack:
        for owner, name in (
            (MPMLite, "step"),
            (MPMLite, "unload_grid"),
            (type(bridge), "step"),
        ):
            stack.enter_context(patch.object(owner, name, forbidden))
        sealed_launch(run, 3)
        sealed_launch(run, 5)
    assert run.result() == dict(completed=8, remaining=0, error=0, failed_frame=0)
    assert sim.steps == 8
    # Compare the physical effect over one step, as in check_coupled. Particle
    # transfer and contact scatter use floating-point atomic reductions; raw G
    # has units 1/s, whereas dt*G is the dimensionless deformation increment.
    for index, (value, old) in enumerate(zip((sim.x, sim.v, sim.F, sim.G), expected)):
        scale = sim.settings.dt if index in (1, 3) else 1.0
        tolerance = 2e-6 if index in (0, 1) else 2e-5
        np.testing.assert_allclose(
            value.numpy() * scale, old * scale, rtol=2e-4, atol=tolerance
        )
    sealed_launch(run, 1)
    assert run.result() == dict(completed=8, remaining=1, error=64, failed_frame=9)
    failed, _, _, _ = make_scene(sweeps=2)
    failure_run = failed.capture_run()
    failed.F.fill_(float("nan"))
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
