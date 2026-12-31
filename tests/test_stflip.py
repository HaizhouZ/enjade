"""Regression checks of the standalone MAC solve and real Hybrid DAT response."""

import itertools
from dataclasses import replace
from typing import Unpack

import numpy as np
import numpy.typing as npt
import pytest
from contracts.scenes import FluidOptions, fluid_scene, plate, slider, solid, water
from contracts.scenes import fluid_settings as settings
from solver_helpers import apic_spin, dat_pair

from enjade import (
    CosseratMaterial,
    MPMCfg,
    MPMClay,
    MPMSettings,
    PlaneCfg,
    Plasticity,
    SceneCfg,
    ShellMaterial,
    Simulation,
    SolverSettings,
    STFLIPCfg,
)
from enjade.api import _compile
from enjade.api.fluid import STFLIP
from enjade.api.rod import CudaRod
from enjade.backend import runtime as gpu
from enjade.core.layout.cosserat import CosseratRod
from enjade.domains.fluid.stflip import STFLIPSettings


@pytest.mark.parametrize("strength", [0.0, 1.0])
def test_sample_clock_and_export(strength: float):
    p = water()
    v = np.tile([1.0, 0, 0], (len(p), 1))
    f = STFLIP(p, v, settings(0.008, jitter=strength))
    for k in range(8):
        f.step()
        f.check()
        lag = f.lag.numpy(expected=np.float32)
        assert np.max(np.abs(lag)) <= 0.004001
        assert (np.std(lag) > 1.0e-4) == bool(strength)
        expected = p + (k + 1) * 0.008 * v
        np.testing.assert_allclose(
            f.x.numpy(expected=np.float32) + lag[:, None] * v, expected, atol=5.0e-6
        )
        np.testing.assert_allclose(
            f.render.numpy(expected=np.float32), expected, atol=5.0e-6
        )
    f.reset()
    assert not np.any(f.lag.numpy(expected=np.float32))
    np.testing.assert_array_equal(f.x.numpy(expected=np.float32), p.astype("f"))


@pytest.mark.parametrize(
    "warm, polynomial", list(itertools.product((False, True), repeat=2))
)
def test_pressure_projection(warm: bool, polynomial: bool):
    p = water()
    f = STFLIP(
        p,
        (p.mean(0) - p) * 10,
        settings(0.004, warm_start=warm, polynomial_pcg=polynomial),
    )
    f.step()
    data = f.check()
    initial, final = data.view("f")[7:9]
    assert data[0] > 0 and initial > 0 and final < initial * 1e-5


@pytest.mark.parametrize("speed", [4.0, 12.0])
@pytest.mark.parametrize("dt", [0.004, 0.008])
def test_subgrid_plate(speed: float, dt: float):
    p = water()
    f = STFLIP(
        p,
        np.tile([0, 0, -speed], (len(p), 1)),
        settings(dt),
        simulation=solid(plate(True), dt),
    )
    assert f.now is not None
    for _ in range(5):
        f.step()
        f.check()
        for field in (f.x, f.render):
            assert field.numpy(expected=np.float32)[:, 2].min() >= 0.120999
    np.testing.assert_array_equal(
        f.now.numpy(expected=np.float32)[:, 2], np.full(4, 0.12, "f")
    )


@pytest.mark.parametrize("iterations", [1, 8])
def test_plate_impulse_and_clock(iterations: int):
    p = water()
    v = np.tile([0, 0, -4.0], (len(p), 1))
    sim = solid(plate(), 0.008)
    assert sim.effective_pcg_options[0].hybrid_dat_coordinates == "unit"
    f = STFLIP(p, v, settings(0.008, coupling_iterations=iterations), simulation=sim)
    assert f.impulse is not None and f.world is not None
    assert f.now is not None
    f.step()
    assert f.check()[3] == 1
    j = f.impulse.numpy(expected=np.float32)
    mass = f.world.model.data.particle_mass
    assert isinstance(mass, gpu.Tensor)
    momentum = (
        f.world.velocity.numpy(expected=np.float32)
        * mass.numpy(expected=np.float32)[:, None]
    )
    if iterations == 1:
        assert j[:, 2].sum() < -0.01
        np.testing.assert_allclose(momentum, j, atol=1e-6)
        np.testing.assert_allclose(
            j.sum(0) + 0.004**3 * 1000 * (f.v.numpy(expected=np.float32) - v).sum(0),
            0,
            atol=1e-5,
        )
    else:
        assert f.residual is not None
        assert f.now.numpy(expected=np.float32)[:, 2].mean() < 0.118
        assert np.linalg.norm(
            f.residual.numpy(expected=np.float32)
        ) < 0.002 * np.linalg.norm(j)
        np.testing.assert_allclose(momentum.sum(0), j.sum(0), atol=2e-6)
    old = f.x.numpy(expected=np.float32)
    f.step()
    assert f.check()[3] == 2 and f.now.numpy(expected=np.float32)[:, 2].max() < 0.12
    f.reset()
    f.step()
    assert f.check()[3] == 1
    np.testing.assert_allclose(f.x.numpy(expected=np.float32), old, atol=2e-6)


def test_articulated_impulse():
    b, j = slider()
    model = _compile.attach_bodies(plate(height=0.04), b, joints=[j])
    model.planes = np.array([[0.0, 0.0, 1.0, 0.0]], np.float32)
    sim = solid(model, 0.004, SolverSettings.mesh_hybrid(inner=5))
    p = np.indices((4, 4, 4)).reshape(3, -1).T * 0.004 + [0.134, 0.134, 0.144]
    f = STFLIP(p, np.tile([0, 0, -2.0], (len(p), 1)), settings(0.004), simulation=sim)
    assert f.world is not None and f.impulse is not None
    f.step()
    f.check()
    assert f.world.body_velocity.numpy(expected=np.float32)[1, 2] < -0.01
    np.testing.assert_allclose(
        f.world.body_velocity.numpy(expected=np.float32)[1, :3] * b[1].mass,
        f.impulse.numpy(expected=np.float32)[f.owner.numpy() == 1].sum(0),
        atol=1e-6,
    )
    f.step()
    f.check()
    assert f.world.body_pose.numpy(expected=np.float32)[1, 2] < 0.11999
    np.testing.assert_allclose(
        f.world.body_pose.numpy(expected=np.float32)[0, :3], b[0].translation
    )


@pytest.mark.parametrize("dt", [0.004, 0.008])
def test_shallow_layer_on_off_grid_floor(dt: float):
    # A depth of 12 mm on a triangle floor that cuts through the MAC cells.
    # A collapsed monolayer still passes a particle-count-only test.
    # Span the tank completely so a spreading sheet cannot fall off an open edge.
    q = np.array([[x, y, 0.1215] for x in [-0.01, 0.07] for y in [-0.01, 0.07]])
    model = _compile.shell(
        ShellMaterial(), q, [[0, 1, 2], [2, 1, 3]], pinned_vertices=range(4)
    )
    x = (np.indices((20, 20, 4)).reshape(3, -1).T + 0.5) * 0.003 + [0, 0, 0.1215]
    cfg = STFLIPSettings(
        (0.06, 0.06, 0.32), dt, 0.006, 0.003, 0.0011, flip=0.85, shifts=1
    )
    f = STFLIP(x, np.zeros_like(x), cfg, simulation=solid(model, dt))
    for _ in range(round(0.2 / dt)):
        f.step()
        f.check()
    q = f.x.numpy(expected=np.float32)
    assert q[:, 2].min() >= 0.12259
    assert np.ptp(q[:, 2]) == pytest.approx(0.009, abs=1.0e-5)
    f.reset()
    np.testing.assert_array_equal(f.x.numpy(expected=np.float32), x.astype("f"))
    f.step()
    assert f.check()[3] == 1


def test_shear_and_air():
    p = water()
    v = p * 0
    v[:, 0] = np.sign(p[:, 1] - 0.14)

    def solve(**options: Unpack[FluidOptions]) -> STFLIP:
        f = STFLIP(p, v, settings(0.004, **options))
        f.step()
        f.check()
        return f

    ref = solve()
    visc = solve(viscosity=10.0)
    assert (
        visc.v.numpy(expected=np.float32)[:, 0].std()
        < 0.9 * ref.v.numpy(expected=np.float32)[:, 0].std()
    )
    gas = solve(air_density=1.2, pressure_iterations=160)
    initial, final = gas.check().view("f")[7:]
    assert final < 1.0e-6 * initial
    assert gas.air is not None
    dry = gas.storage[0].numpy(expected=np.float32).reshape(-1, 3, 9)[:, :, 0] == 0
    assert np.max(abs(gas.air.numpy(expected=np.float32)[dry])) > 0.01
    gas.step()
    gas.check()
    gas.reset()
    assert not gas.air.numpy(expected=np.float32).any()


@pytest.mark.parametrize("r", [0.016, 0.024, 0.032])
def test_laplace_pressure(r: float):
    x = (np.indices((24,) * 3).reshape(3, -1).T + 0.5) * 0.004 - 0.048
    p = x[np.linalg.norm(x, axis=1) < r] + [0.14, 0.14, 0.16]
    f = STFLIP(p, p * 0, settings(0.004, surface_tension=0.072))
    f.step()
    f.check()
    pressure = f.storage[1].numpy(expected=np.float32)[:, 1] * 1000 * 0.008 / 0.004
    assert pressure.max() == pytest.approx(2 * 0.072 / r, rel=0.16)
    assert abs(f.v.numpy(expected=np.float32)).max() < 0.005


@pytest.mark.parametrize(
    "angle,velocity,expected", [(45, 0, 45), (135, 0, 135), (90, 1, 110), (90, -1, 70)]
)
def test_contact_angle(angle: int, velocity: int, expected: int):
    p = water() - [0, 0, 0.142]
    v = np.tile([velocity, 0, 0], (len(p), 1))
    f = STFLIP(
        p,
        v,
        settings(
            0.004,
            surface_tension=0.072,
            contact_angle=angle,
            hysteresis=20 if velocity else 0,
        ),
    )
    f.step()
    f.check()
    assert f.normal is not None
    n = f.normal.numpy(expected=np.float32).reshape(-1, 37, 37, 3)[1]
    # Only deposited liquid faces carry the prescribed slip speed. Dry
    # samples in the smoothed normal field remain in the pinned regime.
    wet = (
        f.storage[0].numpy(expected=np.float32).reshape(-1, 37, 37, 3, 9)[1, :, :, 0, 0]
        > 1e-9
    )
    contact = (n[:, :, 0] > 0.5) & wet
    assert contact.any()
    np.testing.assert_allclose(n[contact, 2], np.cos(np.deg2rad(expected)), atol=1e-6)


@pytest.mark.parametrize("dt", [0.004, 0.008])
def test_swept_rotating_plate(dt: float):
    # Rotate the plate about its Y axis. Right edge rises through the particles.
    p = water() + [0.055, 0, 0]
    f = STFLIP(p, p * 0, settings(dt), simulation=solid(plate(True), dt))
    angle = 1.05
    c, s = np.cos(angle), np.sin(angle)
    R = np.array([[c, 0, -s], [0, 1, 0], [s, 0, c]])
    mid = np.array([0.14, 0.14, 0.12])
    assert f.world is not None and f.now is not None
    f.world.set_targets((f.now.numpy(expected=np.float32) - mid) @ R.T + mid)
    f.step()
    f.check()
    np.testing.assert_allclose(
        f.now.numpy(expected=np.float32)[1, 2], 0.12 + 0.1 * s, atol=1e-5
    )
    for field in [f.x, f.render]:
        assert ((field.numpy(expected=np.float32) - mid) @ R[:, 2]).min() >= 0.000998


def test_strong_replay_does_not_accumulate_plastic_flow():
    p = water() + [0, 0, 0.1]
    q = np.array([[0.04, 0.04, 0.08], [0.24, 0.04, 0.08], [0.04, 0.24, 0.08]])

    def run(iterations: int):
        model = _compile.shell(
            ShellMaterial(),
            q,
            [[0, 1, 2]],
            pinned_vertices=range(3),
            plasticity=Plasticity(yield_strain=0.01, rate=40),
        )
        f = STFLIP(
            p,
            p * 0,
            settings(0.004, coupling_iterations=iterations),
            simulation=solid(model, 0.004),
        )
        assert f.world is not None
        f.world.set_targets(q * [1.1, 1, 1])
        f.step()
        assert f.check()[3] == 1
        pose = f.world.reference_snapshot()["tri_poses"]
        f.step()
        assert f.check()[3] == 2
        return pose

    np.testing.assert_allclose(run(4), run(1), rtol=1e-6)


@pytest.mark.parametrize("dt", [0.004, 0.008])
def test_light_plate_fixed_point(dt: float):
    p = water()
    v = np.tile([0, 0, -0.032 / dt], (len(p), 1))

    def impact(k: int):
        model = _compile.shell(
            ShellMaterial(density=200), plate().rest, [[0, 1, 2], [2, 1, 3]]
        )
        f = STFLIP(
            p,
            v,
            settings(dt, coupling_iterations=k, relaxation=0.2),
            simulation=solid(model, dt),
        )
        f.step()
        assert f.check()[3] == 1
        assert f.now is not None and f.residual is not None and f.impulse is not None
        assert f.now.numpy(expected=np.float32)[:, 2].mean() < 0.116
        return np.linalg.norm(f.residual.numpy(expected=np.float32)) / np.linalg.norm(
            f.impulse.numpy(expected=np.float32)
        )

    loose = impact(4)
    tight = impact(16)
    assert tight < 0.002 and tight < 0.1 * loose


@pytest.mark.parametrize("dt", [0.002, 0.004, 0.008])
def test_balanced_flat_film_and_diagnostics(dt: float):
    x = (np.indices((16, 12, 2)).reshape(3, -1).T + 0.5) * 0.003
    f = STFLIP(
        x,
        0 * x,
        STFLIPSettings(
            (0.048, 0.036, 0.048),
            dt,
            0.006,
            0.003,
            0.001,
            surface_tension=0.072,
            viscosity=0.001,
            diagnostics=True,
            shifts=1,
        ),
    )
    for _ in range(round(0.32 / dt)):
        f.step()
    f.check()
    np.testing.assert_allclose(f.x.numpy(expected=np.float32), x, atol=2e-6)
    energy = f.energy()
    assert len(energy) == 9
    assert energy["projection"][0] < 1.0e-10
    assert energy["shifting"][1] == pytest.approx(
        9.81 * 0.003 * 1000 * 0.003**3 * len(x), rel=2.0e-5
    )
    assert energy["shifting"][0] < 1.0e-10


def test_tangential_slip_and_manufactured_viscous_mode():
    # Cosine shear with Neumann ends. Compare the discrete Helmholtz
    # solve to its exact eigenmode amplification, before pressure.
    dx = 0.006
    n = 16
    dt = 0.004
    mu = 1.0
    x = (np.indices((16, 2 * n, 10)).reshape(3, -1).T + 0.5) * 0.003
    v = x * 0
    v[:, 0] = np.cos(np.pi * x[:, 1] / (n * dx))

    def solve(slip: float | None):
        f = STFLIP(
            x,
            v,
            STFLIPSettings(
                (8 * dx, n * dx, 8 * dx),
                dt,
                dx,
                0.003,
                0.001,
                gravity=(0, 0, 0),
                viscosity=mu,
                wall_slip=slip,
                diagnostics=True,
            ),
        )
        f.step()
        f.check()
        e = f.energy()
        return e["diffusion"][0] / e["gravity_wall"][0]

    free = solve(None)
    amplification = 1 / (1 + mu * 0.001 * dt / dx**2 * 4 * np.sin(np.pi / (2 * n)) ** 2)
    assert free == pytest.approx(amplification**2, abs=3e-4)
    assert solve(0) < solve(dx) < free < 1


def test_sparse_reentry_matches_dense_with_warm_start():
    p = water()
    v = p * 0 + [0.6, 0, 0]
    results: list[npt.NDArray[np.float32]] = []
    for sparse in [False, True]:
        f = STFLIP(
            p, v, settings(0.004, sparse=sparse, jitter=0, viscosity=0.001, shifts=1)
        )
        for _ in range(20):
            f.step()
        f.check()
        results.append(f.x.numpy(expected=np.float32))
        f.reset()
        f.step()
        f.check()
        np.testing.assert_allclose(
            f.x.numpy(expected=np.float32), p + 0.004 * v, atol=1.0e-6
        )
    np.testing.assert_allclose(results[0], results[1], atol=1.0e-5)


def test_adaptive_replay_and_unchanged_solid_clock():
    x = water()
    f = STFLIP(
        x,
        x * 0,
        settings(0.004, coupling_iterations=6, coupling_tolerance=1.0e-3),
        simulation=solid(plate(), 0.004),
    )
    for i in range(3):
        f.step()
        assert f.check()[3] == i + 1
        assert f.last_iterations == 1 and f.last_relative_residual == 0


def test_disabled_optimizations_and_cold_pcg():
    x = water()
    v = (x.mean(0) - x) * 2
    results: list[npt.NDArray[np.float32]] = []
    for sparse in (True, False):
        cfg = settings(
            0.004,
            balanced=False,
            sparse=sparse,
            cache_bins=False,
            sort_particles=False,
            warm_start=False,
            pressure_tolerance=0,
            shifts=1,
        )
        f = STFLIP(x, v, cfg)
        for _ in range(3):
            f.step()
        f.check()
        results.append(f.x.numpy(expected=np.float32))
    np.testing.assert_allclose(results[0], results[1], atol=1.0e-6)


def test_resolved_drop_merger_keeps_mass():
    x = water()
    x = np.vstack((x - [0.02, 0, 0], x + [0.02, 0, 0]))
    v = x * 0
    v[:, 0] = np.sign(0.14 - x[:, 0]) * 0.5
    f = STFLIP(x, v, settings(0.004, surface_tension=0.072))
    _, vol = f.droplets()
    assert len(vol) == 2
    for _ in range(6):
        f.step()
    f.check()
    _, merged = f.droplets()
    assert len(merged) == 1 and merged.sum() == pytest.approx(vol.sum())


def test_static_mesh_bin_cache_and_stencil_clipping():
    x = water() - [0, 0, 0.022]
    reference: npt.NDArray[np.float32] | None = None
    for cache in [False, True]:
        f = STFLIP(
            x,
            0 * x,
            settings(0.004, cache_bins=cache),
            simulation=solid(plate(True), 0.004),
        )
        for _ in range(2):
            f.step()
        assert f.check()[1] > 0
        mass = (
            f.storage[1]
            .numpy(expected=np.float32)[:, 0]
            .reshape(-1, f.args.ny, f.args.nx)
        )
        z = (np.arange(len(mass)) - 0.5) * 0.008
        assert not mass[z < 0.12].any()
        if not cache:
            reference = mass
        else:
            assert reference is not None
            np.testing.assert_allclose(mass, reference, atol=2.0e-6)


def test_immersed_rod_fem_and_plastic_mpm():
    from stflip_suite import setup

    sim, _, _ = setup("mixed", 250, 0.006, False, False)
    f = sim.flow
    m = sim.mpm
    assert f is not None and m is not None and sim.rod is not None
    assert f.impulse is not None
    ids = [
        m.fem_offset,
        m.fem_offset + sim.rod.n * sim.rod.k,
        f.args.nv - 6 * len(m.x),
        f.args.nv,
    ]
    loads = np.zeros(3)
    for _ in range(12):
        sim.step()
        f.check()
        j = f.impulse.numpy(expected=np.float32)
        loads += [np.linalg.norm(j[a:b]) for a, b in itertools.pairwise(ids)]
    assert np.all(loads > 0)
    assert f.shell_count == len(m.x)
    assert sim.rod.frames == 12
    sim.reset()
    sim.step()
    assert f.check()[3] == sim.rod.frames == 1


@pytest.fixture
def contact_rod():
    pos = np.linspace([0.04, 0.04, 0.12], [0.20, 0.04, 0.12], 11)
    return CudaRod(CosseratRod(pos, material=CosseratMaterial()), 0.002, contact=True)


def test_stale_rod_rejected_before_binding_and_replay(contact_rod: CudaRod):
    rod = contact_rod
    points = water()
    assert rod.simulation is not None and rod.world is not None
    rod.simulation.sweeps += 1
    with pytest.raises(RuntimeError, match="bindings changed"):
        STFLIP(points, points * 0, settings(0.002), rod=rod)
    rod.simulation.sweeps -= 1
    flow = STFLIP(points, points * 0, settings(0.002), rod=rod)
    flow.step()
    with pytest.raises(RuntimeError, match="through CudaRod"):
        rod.simulation.step()
    rod.step()
    with pytest.raises(RuntimeError, match="advanced independently"):
        flow.step()
    flow.reset()
    flow.step()
    before = rod.nodes.numpy(), flow.x.numpy(expected=np.float32)
    rod.simulation.sweeps += 1
    for operation in (flow.step, flow.reset):
        with pytest.raises(RuntimeError, match="bindings changed"):
            operation()
        assert rod.frames == 1
        np.testing.assert_array_equal(rod.nodes.numpy(), before[0])
        np.testing.assert_array_equal(flow.x.numpy(expected=np.float32), before[1])
    rod.simulation.sweeps -= 1
    rod.world.model.contact.capacity = 2 * rod.world.cap
    flow.reset()
    flow.step()
    assert flow.check()[3] == rod.frames == 1


def test_radius_grazes_plate_edge_without_center_crossing():
    # Both endpoints clear the edge. The swept sphere touches it halfway.
    for gap in (0.0005, 0.0015):
        initial = np.array([[0.04 - gap, 0.147, 0.1216]])
        f = STFLIP(
            initial,
            [[0, 0, -0.8]],
            settings(0.004, jitter=0, flip=1, balanced=False),
            simulation=solid(plate(True), 0.004),
        )
        f.step()
        f.check()
        x = f.x.numpy(expected=np.float32)[0]
        if gap < f.settings.radius:
            assert f.impulse is not None
            assert x[0] < initial[0, 0] and x[2] > 0.12
            assert np.hypot(x[0] - 0.04, x[2] - 0.12) >= f.settings.radius - 1e-7
            impulse = f.impulse.numpy(expected=np.float32)[:, 0].sum()
            assert impulse > 0
            assert impulse == pytest.approx(
                -f.v.numpy(expected=np.float32)[0, 0] * 1000 * 0.004**3, abs=1e-9
            )
        else:
            assert x[0] == pytest.approx(initial[0, 0]) and x[2] < 0.12


@pytest.mark.parametrize("bins", [0, 64])
def test_wall_cells_match_swept_boxes(monkeypatch: pytest.MonkeyPatch, bins: int):

    from enjade.backend import runtime as gpu
    from enjade.core.budget import MeshBudget
    from enjade.core.search import cell_queries

    # Force collisions in a 64-slot bucket and include a long moving face.
    q = np.array(
        [[0.045, 0.045, 0.045], [0.049, 0.045, 0.045], [0.045, 0.049, 0.045]],
        np.float32,
    )
    prev = np.tile(q, (71, 1))
    now = prev.copy()
    now[-1] += [0.044, 0.02, 0.03]
    tri = np.arange(len(q) * 71, dtype=np.int32).reshape(-1, 3)
    sim = solid(plate(True), 0.004)
    world = sim.world
    shape = (13, 11, 12)
    h, margin = 0.008, 0.005
    head = gpu.full(int(np.prod(shape)), -1, dtype="int32")
    links = gpu.empty((10000, 2), dtype="int32")
    counts = gpu.zeros(3, dtype="int32")

    def frontier(
        budget: MeshBudget, faces: int, shape: tuple[int, int, int]
    ) -> tuple[int, int]:
        return bins, 1

    monkeypatch.setattr(MeshBudget, "cell_frontier", frontier)
    assert world.mesh_budget is not None
    bvh = world.preparation.tree(gpu.tensor(now), gpu.tensor(tri), 0)
    for run in cell_queries(
        world.mesh_budget,
        bvh,
        gpu.tensor(tri),
        gpu.tensor(prev),
        gpu.tensor(now),
        None,
        head,
        links,
        counts,
        shape,
        h,
        margin,
    ):
        run()
    expected: set[tuple[int, int]] = set()
    for i, face in enumerate(tri):
        both = np.vstack([prev[face], now[face]])
        lo = np.maximum(0, np.floor((both.min(0) - margin) / h).astype(int) + 1)
        hi = np.minimum(shape, np.floor((both.max(0) + margin) / h).astype(int) + 2)
        for x, y, z in itertools.product(
            *(range(a, b) for a, b in zip(lo, hi, strict=True))
        ):
            expected.add((x + shape[0] * (y + shape[1] * z), i))
    assert counts.numpy(expected=np.int32).tolist() == [0, len(expected), 0]
    pairs = links.numpy(expected=np.int32)
    for cell, k in enumerate(head.numpy(expected=np.int32)):
        while k >= 0:
            i = int(pairs[k, 0])
            k = int(pairs[k, 1])
            expected.remove((cell, i))
    assert not expected


@pytest.mark.parametrize(
    "wall",
    ["plane", "box", "sphere", "capsule", "cylinder", "convex", "particles", "mixed"],
)
def test_domain_boundary(wall: str):
    x = water(3)
    cfg = settings(0.002, gravity=(0, 0, -9.81))
    scene = SceneCfg(
        fluids={
            "water": STFLIPCfg(
                positions=x,
                velocities=np.tile([0.0, 0.0, -5.0], (len(x), 1)),
                settings=cfg,
            )
        }
    )
    if wall == "plane":
        assert isinstance(scene.planes, dict)
        scene.planes["floor"] = PlaneCfg(normal=(0, 0, 1), offset=0.12)
    elif wall not in ("particles", "mixed"):
        slab, _ = dat_pair(wall, "mesh")
        assert isinstance(slab.translation, np.ndarray)
        slab.translation[:] = [0.134, 0.134, 0.09 if wall == "capsule" else 0.10]
        scene.obstacles = (slab,)
    else:
        assert isinstance(scene.mpm, dict)
        if wall != "particles":
            scene.mpm.update(fluid_scene("mixed").mpm)
        scene.mpm["clay2"] = MPMCfg(
            positions=np.indices((5, 5, 2)).reshape(3, -1).T * 0.006
            + [0.122, 0.122, 0.112],
            rest_volumes=0.006**3,
            material=MPMClay(),
            settings=MPMSettings(nodes=24, spacing=0.012, dt=cfg.dt, sweeps=5),
        )
    sim = Simulation(scene)
    assert sim.capture_run().launch(3).result()["error"] == 0
    flow = sim.world.flow
    assert flow is not None and flow.tri is not None
    flow.check()
    faces = flow.tri.numpy()
    assert (np.diff(np.sort(faces, axis=1), axis=1) > 0).all()
    if wall == "mixed":
        assert sim.world.model.mpm is not None
        assert len(flow.tri) == 8 * len(sim.world.model.mpm.x)
        assert not sim.world.has_mesh_contact_pairs()
        assert not sim.world.tree_specs
        m = sim.world.model.mpm
        assert m is not None
        np.testing.assert_allclose(
            m.embedding_state.positions.numpy(expected=np.float32),
            m.x.numpy(expected=np.float32),
            atol=1e-6,
        )
    if wall == "plane":
        assert flow.x.numpy(expected=np.float32)[:, 2].min() >= 0.12099
    elif scene.obstacles:
        assert sim.world.body_velocity.numpy()[0, 2] < -0.06
    else:
        assert sim.world.model.mpm is not None
        assert sim.world.model.mpm.v.numpy(expected=np.float32)[:, 2].min() < -0.06
    if flow.shell_count:
        # A zero-resultant couple must survive transfer to the APIC spin.
        from enjade.backend import runtime as gpu

        m = sim.world.model.mpm
        assert m is not None and flow.now is not None and flow.impulse is not None
        ids = np.arange(len(m.x))
        first = len(flow.now) - 6 * len(ids)
        offsets = (
            flow.now.numpy(expected=np.float32)[first:].reshape(-1, 6, 3)
            - m.x.numpy(expected=np.float32)[ids, None]
        )
        impulse = np.zeros(flow.now.shape, np.float32)
        load = impulse[first:].reshape(-1, 6, 3)
        load[:, :3] = np.roll(np.eye(3), 1, axis=1) * 1.0e-5
        load[:, 3:] = -load[:, :3]
        # Superpose translation on alternating samples. Other materials
        # in the same grid must receive neither impulse nor spin.
        load[1::2] += np.array([1.0, -2.0, 3.0], np.float32) * 1.0e-6
        before = m.G.numpy().astype(float)
        v = m.v.numpy(expected=np.float32)
        flow.impulse.copy_(gpu.tensor(impulse))
        flow.apply_feedback(flow.impulse)
        linear = np.zeros_like(v)
        angular = np.zeros_like(v)
        linear[ids] = load.sum(1)
        angular[ids] = np.cross(offsets, load).sum(1)
        mass = m.mass.numpy(expected=np.float32)
        np.testing.assert_allclose(
            (m.v.numpy(expected=np.float32) - v) * mass[:, None], linear, atol=2e-10
        )
        delta = (m.G.numpy() - before).reshape(-1, 3, 3)
        spin = apic_spin(m.x.numpy().astype(float), delta, mass, m.settings.spacing)
        np.testing.assert_allclose(spin, angular, atol=2e-11)
        np.testing.assert_allclose(delta + delta.transpose(0, 2, 1), 0.0, atol=2e-5)


@pytest.mark.parametrize("plane", [False, True])
def test_zero_radius_keeps_other_boundaries(plane: bool):
    scene = fluid_scene("none")
    clay = fluid_scene("mixed").mpm["clay"]
    assert clay.settings is not None
    assert isinstance(scene.mpm, dict)
    scene.mpm["points"] = replace(
        clay, settings=replace(clay.settings, particle_radius_ratio=0)
    )
    if plane:
        assert isinstance(scene.planes, dict)
        scene.planes["floor"] = PlaneCfg(normal=(0, 0, 1), offset=0.12)
    sim = Simulation(scene)
    assert sim.world.flow is not None and sim.world.flow.tri is not None
    assert len(sim.world.flow.tri) == 2 * int(plane)
    assert sim.capture_run().launch(2).result()["error"] == 0
