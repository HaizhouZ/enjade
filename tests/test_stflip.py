"""Regression checks of the standalone MAC solve and real Hybrid DAT response."""

import itertools

import numpy as np
import pytest
from contracts.scenes import fluid_settings as settings
from contracts.scenes import plate, slider, solid, water
from solver_helpers import seed_crack, seed_section

from enjade import ShellMaterial, SolverSettings
from enjade.solver.stflip import STFLIP, STFLIPSettings


@pytest.mark.parametrize("strength", [0.0, 1.0])
def test_sample_clock_and_export(strength):
    p = water()
    v = np.tile([1.0, 0, 0], (len(p), 1))
    f = STFLIP(p, v, settings(0.008, jitter=strength))
    for k in range(8):
        f.step()
        f.check()
        lag = f.lag.numpy()
        assert np.max(np.abs(lag)) <= 0.004001
        assert (np.std(lag) > 1.0e-4) == bool(strength)
        expected = p + (k + 1) * 0.008 * v
        np.testing.assert_allclose(
            f.x.numpy() + lag[:, None] * v, expected, atol=5.0e-6
        )
        np.testing.assert_allclose(f.render.numpy(), expected, atol=5.0e-6)
    f.reset()
    assert not np.any(f.lag.numpy())
    np.testing.assert_array_equal(f.x.numpy(), p.astype("f"))


@pytest.mark.parametrize("warm, polynomial", list(itertools.product((False, True), repeat=2)))
def test_pressure_projection(warm, polynomial):
    p = water()
    f = STFLIP(p, (p.mean(0) - p) * 10,
               settings(0.004, warm_start=warm, polynomial_pcg=polynomial))
    f.step()
    data = f.check()
    initial, final = data.view("f")[7:9]
    assert data[0] > 0 and initial > 0 and final < initial * 1e-5


@pytest.mark.parametrize("speed", [4.0, 12.0])
@pytest.mark.parametrize("dt", [0.004, 0.008])
def test_subgrid_plate(speed, dt):
    p = water()
    f = STFLIP(
        p,
        np.tile([0, 0, -speed], (len(p), 1)),
        settings(dt),
        simulation=solid(plate(True), dt),
    )
    for _ in range(5):
        f.step()
        f.check()
        for field in (f.x, f.render):
            assert field.numpy()[:, 2].min() >= 0.120999
    np.testing.assert_array_equal(f.now.numpy()[:, 2], np.full(4, 0.12, "f"))


def test_free_plate_impulse():
    p = water()
    model = plate()
    sim = solid(model, 0.008)
    assert sim.effective_pcg_options[0].hybrid_dat_coordinates == "unit"
    v = np.tile([0, 0, -4.0], (len(p), 1))
    f = STFLIP(p, v, settings(0.008), simulation=sim)
    f.step()
    f.check()
    j = f.impulse.numpy()
    assert j[:, 2].sum() < -0.01
    np.testing.assert_allclose(
        model.data.particle_mass.numpy()[:, None] * f.world.velocity.numpy(),
        j,
        atol=1e-6,
    )
    np.testing.assert_allclose(
        j.sum(0) + 0.004**3 * 1000 * (f.v.numpy() - v).sum(0), 0, atol=1.0e-5
    )
    f.step()
    f.check()
    assert f.now.numpy()[:, 2].max() < 0.12


def test_articulated_impulse():
    b, j = slider()
    model = plate(height=0.04).with_bodies(b, joints=[j])
    model.planes = np.array([[0.0, 0.0, 1.0, 0.0]], np.float32)
    sim = solid(model, 0.004, SolverSettings.mesh_hybrid(inner=5))
    p = np.indices((4, 4, 4)).reshape(3, -1).T * 0.004 + [0.134, 0.134, 0.144]
    f = STFLIP(p, np.tile([0, 0, -2.0], (len(p), 1)), settings(0.004), simulation=sim)
    f.step()
    f.check()
    assert f.world.body_velocity.numpy()[1, 2] < -0.01
    np.testing.assert_allclose(
        f.world.body_velocity.numpy()[1, :3] * b[1].mass,
        f.impulse.numpy()[f.owner.numpy() == 1].sum(0),
        atol=1e-6,
    )
    f.step()
    f.check()
    assert f.world.body_pose.numpy()[1, 2] < 0.11999
    np.testing.assert_allclose(f.world.body_pose.numpy()[0, :3], b[0].translation)


@pytest.mark.parametrize("dt", [0.004, 0.008])
def test_shallow_layer_on_off_grid_floor(dt):
    # A depth of 12 mm on a triangle floor that cuts through the MAC cells.
    # A collapsed monolayer still passes a particle-count-only test.
    # Span the tank completely so a spreading sheet cannot fall off an open edge.
    q = np.array([[x, y, 0.1215] for x in [-0.01, 0.07] for y in [-0.01, 0.07]])
    model = ShellMaterial().create_model(
        q, [[0, 1, 2], [2, 1, 3]], pinned_vertices=range(4)
    )
    x = (np.indices((20, 20, 4)).reshape(3, -1).T + 0.5) * 0.003 + [0, 0, 0.1215]
    cfg = STFLIPSettings(
        (0.06, 0.06, 0.32), dt, 0.006, 0.003, 0.0011, flip=0.85, shifts=1
    )
    f = STFLIP(x, np.zeros_like(x), cfg, simulation=solid(model, dt))
    for _ in range(round(0.2 / dt)):
        f.step()
        f.check()
    q = f.x.numpy()
    assert q[:, 2].min() >= 0.12259
    assert np.ptp(q[:, 2]) == pytest.approx(0.009, abs=1.0e-5)
    f.reset()
    np.testing.assert_array_equal(f.x.numpy(), x.astype("f"))
    f.step()
    assert f.check()[3] == 1


def test_shear_and_air():
    p = water()
    v = p * 0
    v[:, 0] = np.sign(p[:, 1] - 0.14)

    def solve(**options):
        f = STFLIP(p, v, settings(0.004, **options))
        f.step()
        f.check()
        return f

    ref = solve()
    visc = solve(viscosity=10.0)
    assert visc.v.numpy()[:, 0].std() < 0.9 * ref.v.numpy()[:, 0].std()
    gas = solve(air_density=1.2, pressure_iterations=160)
    initial, final = gas.check().view("f")[7:]
    assert final < 1.0e-6 * initial
    dry = gas.storage[0].numpy().reshape(-1, 3, 9)[:, :, 0] == 0
    assert np.max(abs(gas.air.numpy()[dry])) > 0.01
    gas.step()
    gas.check()
    gas.reset()
    assert not gas.air.numpy().any()


@pytest.mark.parametrize("r", [0.016, 0.024, 0.032])
def test_laplace_pressure(r):
    x = (np.indices((24,) * 3).reshape(3, -1).T + 0.5) * 0.004 - 0.048
    p = x[np.linalg.norm(x, axis=1) < r] + [0.14, 0.14, 0.16]
    f = STFLIP(p, p * 0, settings(0.004, surface_tension=0.072))
    f.step()
    f.check()
    pressure = f.storage[1].numpy()[:, 1] * 1000 * 0.008 / 0.004
    assert pressure.max() == pytest.approx(2 * 0.072 / r, rel=0.16)
    assert abs(f.v.numpy()).max() < 0.005


@pytest.mark.parametrize(
    "angle,velocity,expected", [(45, 0, 45), (135, 0, 135), (90, 1, 110), (90, -1, 70)]
)
def test_contact_angle(angle, velocity, expected):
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
    n = f.normal.numpy().reshape(-1, 37, 37, 3)[1]
    # Only deposited liquid faces carry the prescribed slip speed. Dry
    # samples in the smoothed normal field remain in the pinned regime.
    wet = f.storage[0].numpy().reshape(-1, 37, 37, 3, 9)[1, :, :, 0, 0] > 1e-9
    contact = (n[:, :, 0] > 0.5) & wet
    assert contact.any()
    np.testing.assert_allclose(n[contact, 2], np.cos(np.deg2rad(expected)), atol=1e-6)


def test_strong_coupling_single_clock():
    p = water()
    v = np.tile([0, 0, -4.0], (len(p), 1))
    f = STFLIP(
        p, v, settings(0.008, coupling_iterations=8), simulation=solid(plate(), 0.008)
    )
    f.step()
    assert f.check()[3] == 1
    assert f.now.numpy()[:, 2].mean() < 0.118
    assert np.linalg.norm(f.residual.numpy()) < 0.002 * np.linalg.norm(
        f.impulse.numpy()
    )
    momentum = (
        f.world.velocity.numpy() * f.world.model.data.particle_mass.numpy()[:, None]
    ).sum(0)
    np.testing.assert_allclose(momentum, f.impulse.numpy().sum(0), atol=2e-6)
    old = f.x.numpy()
    f.step()
    assert f.check()[3] == 2
    f.reset()
    f.step()
    assert f.check()[3] == 1
    np.testing.assert_allclose(f.x.numpy(), old, atol=2e-6)


def test_wall_cut(monkeypatch):
    p = water()
    v = np.tile([0, 0, -1.0], (len(p), 1))
    f = STFLIP(
        p,
        v,
        settings(0.004, dynamic_topology=True, coupling_iterations=2),
        simulation=solid(plate(True), 0.004),
    )
    f.step()
    old = f.x.numpy()
    world, graph, handle = f.world, f.simulation.graph, f.handle

    def reject_rebind(candidate):
        assert candidate.world is not world
        raise RuntimeError("fluid migration failed")

    with monkeypatch.context() as patch:
        patch.setattr(STFLIP, "_restore_flow", reject_rebind)
        with pytest.raises(RuntimeError, match="fluid migration failed"):
            seed_crack(f._editor(), [0.14, 0.1, 0], [1, 0, 0], gap=0.04)
    assert f.handle is handle and f.simulation.graph is graph
    assert f.simulation.world is world
    f.check()
    assert seed_crack(f._editor(), [0.14, 0.1, 0], [1, 0, 0], gap=0.04)
    np.testing.assert_array_equal(f.x.numpy(), old)
    assert f.args.nt > 2
    for _ in range(12):
        f.step()
    assert f.check()[3] == 13
    assert f.x.numpy()[:, 2].min() < 0.11
    f.reset()
    np.testing.assert_array_equal(f.x.numpy(), old)
    f.step()
    f.check()


@pytest.mark.parametrize("dt", [0.004, 0.008])
def test_swept_rotating_plate(dt):
    # Rotate the plate about its Y axis. Right edge rises through the particles.
    p = water() + [0.055, 0, 0]
    f = STFLIP(p, p * 0, settings(dt), simulation=solid(plate(True), dt))
    angle = 1.05
    c, s = np.cos(angle), np.sin(angle)
    R = np.array([[c, 0, -s], [0, 1, 0], [s, 0, c]])
    mid = np.array([0.14, 0.14, 0.12])
    f.world.set_targets((f.now.numpy() - mid) @ R.T + mid)
    f.step()
    f.check()
    np.testing.assert_allclose(f.now.numpy()[1, 2], 0.12 + 0.1 * s, atol=1e-5)
    for field in [f.x, f.render]:
        assert ((field.numpy() - mid) @ R[:, 2]).min() >= 0.000998


def test_strong_replay_does_not_accumulate_plastic_flow():
    from enjade import Plasticity

    p = water() + [0, 0, 0.1]
    q = np.array([[0.04, 0.04, 0.08], [0.24, 0.04, 0.08], [0.04, 0.24, 0.08]])

    def run(iterations):
        model = ShellMaterial().create_model(
            q,
            [[0, 1, 2]],
            pinned_vertices=range(3),
            plasticity=Plasticity(yield_strain=0.01, rate=40),
        )
        f = STFLIP(
            p,
            p * 0,
            settings(0.004, coupling_iterations=iterations, dynamic_topology=True),
            simulation=solid(model, 0.004),
        )
        f.world.set_targets(q * [1.1, 1, 1])
        f.step()
        assert f.check()[3] == 1
        pose = f.world.reference_snapshot()["tri_poses"]
        assert f.fracture(0.04)
        f.step()
        assert f.check()[3] == 2
        return pose

    np.testing.assert_allclose(run(4), run(1), rtol=1e-6)


@pytest.mark.parametrize("dt", [0.004, 0.008])
def test_light_plate_fixed_point(dt):
    p = water()
    v = np.tile([0, 0, -0.032 / dt], (len(p), 1))

    def impact(k):
        model = ShellMaterial(density=200).create_model(
            plate().rest, [[0, 1, 2], [2, 1, 3]]
        )
        f = STFLIP(
            p,
            v,
            settings(dt, coupling_iterations=k, relaxation=0.2),
            simulation=solid(model, dt),
        )
        f.step()
        assert f.check()[3] == 1
        assert f.now.numpy()[:, 2].mean() < 0.116
        return np.linalg.norm(f.residual.numpy()) / np.linalg.norm(f.impulse.numpy())

    loose = impact(4)
    tight = impact(16)
    assert tight < 0.002 and tight < 0.1 * loose


@pytest.mark.parametrize("dt", [0.002, 0.004, 0.008])
def test_balanced_flat_film_and_diagnostics(dt):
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
    np.testing.assert_allclose(f.x.numpy(), x, atol=2e-6)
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

    def solve(slip):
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
    results = []
    for sparse in [False, True]:
        f = STFLIP(
            p, v, settings(0.004, sparse=sparse, jitter=0, viscosity=0.001, shifts=1)
        )
        for _ in range(20):
            f.step()
        f.check()
        results.append(f.x.numpy())
        f.reset()
        f.step()
        f.check()
        np.testing.assert_allclose(f.x.numpy(), p + 0.004 * v, atol=1.0e-6)
    np.testing.assert_allclose(*results, atol=1.0e-5)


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
    results = []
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
        results.append(f.x.numpy())
    np.testing.assert_allclose(*results, atol=1.0e-6)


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
        mass = f.storage[1].numpy()[:, 0].reshape(-1, f.args.ny, f.args.nx)
        z = (np.arange(len(mass)) - 0.5) * 0.008
        assert not mass[z < 0.12].any()
        if not cache:
            reference = mass
        else:
            np.testing.assert_allclose(mass, reference, atol=2.0e-6)


def test_immersed_rod_fem_and_plastic_skin():
    from stflip_suite import setup

    f, _, _ = setup("mixed", 250, 0.006, False, False)
    m = f.world.model.mpm
    ids = [m.nodes, m.fem_offset, m.fem_offset + f.rod.n * f.rod.k, f.args.nv]
    loads = np.zeros(3)
    for _ in range(12):
        f.step()
        f.check()
        j = f.impulse.numpy()
        loads += [np.linalg.norm(j[a:b]) for a, b in itertools.pairwise(ids)]
    assert np.all(loads > 0)
    assert len(np.unique(f.skin_ids.numpy())) > f.skin_ids.shape[1]
    assert f.rod.frames == 12
    f.reset()
    f.step()
    assert f.check()[3] == f.rod.frames == 1


@pytest.fixture
def contact_rod():
    from enjade import CosseratMaterial, CudaRod

    pos = np.linspace([.04, .04, .12], [.20, .04, .12], 11)
    return CudaRod(CosseratMaterial().create_rod(pos), .002, contact=True)


def test_replaced_rod_invalidates_coupling_before_writes(contact_rod):
    rod = contact_rod
    points = water()
    flow = STFLIP(points, np.zeros_like(points), settings(0.002), rod=rod)
    flow.step()
    flow.check()
    seed_section(rod, 4, gap=0.002)
    rod.step()
    before = rod.nodes.numpy()
    frames = rod.frames
    for operation in (flow.step, flow.check, flow.reset):
        with pytest.raises(RuntimeError, match="Rebind ST-FLIP"):
            operation()
        assert rod.frames == frames
        np.testing.assert_array_equal(rod.nodes.numpy(), before)


def test_stale_rod_rejected_before_binding_and_replay(contact_rod):
    rod = contact_rod
    points = water()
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
    before = rod.nodes.numpy(), flow.x.numpy()
    rod.simulation.sweeps += 1
    for operation in (flow.step, flow.reset):
        with pytest.raises(RuntimeError, match="bindings changed"):
            operation()
        assert rod.frames == 1
        np.testing.assert_array_equal(rod.nodes.numpy(), before[0])
        np.testing.assert_array_equal(flow.x.numpy(), before[1])


@pytest.mark.parametrize("continuous", [False, True])
def test_skin_impulse_has_local_support_and_preserves_moment(continuous):
    from contracts.scenes import fluid_scene
    from solver_helpers import apic_spin
    from stflip_suite import shell

    from enjade import MPMCfg, MPMSettings, Simulation, TriangleMeshCfg

    scene = fluid_scene("none")
    cfg = MPMSettings(nodes=24, spacing=.012, dt=.002, sweeps=5, continuous_embedding=continuous)
    for name, center in zip(("a", "b"), (.065, .205), strict=True):
        c = np.array([center, .18, .14])
        x = (np.indices((2, 2, 2)).reshape(3, -1).T - .5) * .006 + c
        vertices, faces = shell(np.full(3, .012), c - .006, 1, True)
        scene.mpm[name] = MPMCfg(positions=x, rest_volumes=.006**3, settings=cfg,
                                 surface=TriangleMeshCfg(vertices=vertices, faces=faces))
    sim = Simulation(scene)
    flow, m = sim.world.flow, sim.world.mpm
    start = sim.world.model.material_slice("skin").start
    force = np.zeros(flow.impulse.shape, np.float32)
    force[start] = [1e-5, -2e-5, 3e-5]
    flow.impulse.copy_(force)
    flow._feedback(flow.impulse)
    mass = m.mass.numpy().astype(float)
    x = m.x.numpy().astype(float)
    impulse = mass[:, None] * m.v.numpy()
    spin = apic_spin(x, m.G.numpy().reshape(-1, 3, 3), mass, cfg.spacing)
    np.testing.assert_array_equal(impulse[8:], 0)
    np.testing.assert_array_equal(spin[8:], 0)
    np.testing.assert_allclose(impulse.sum(0), force[start], atol=2e-11)
    arm = x - flow.now.numpy()[start]
    np.testing.assert_allclose((np.cross(arm, impulse) + spin).sum(0), 0, atol=2e-12)
    flow.check()

    # Move the loaded sample out of both particle stencils. Stale weights
    # would kick the original block again instead of detecting lost support.
    sim.world.position_data[start:start + 1].copy_(np.array([[.135, .18, .14]], np.float32))
    before = m.v.numpy()
    flow._feedback(flow.impulse)
    with pytest.raises(RuntimeError, match="code 8 "):
        flow.check()
    np.testing.assert_array_equal(m.v.numpy(), before)


def test_cut_skin_impulse_stays_on_loaded_fragment():
    from stflip_suite import mixture

    from enjade import Topology

    rod = mixture(0.002)
    editor = Topology(rod)
    for axis, value in enumerate((0.107, 0.071)):
        normal = np.eye(3)[axis]
        assert seed_crack(editor, normal * value, normal, gap=0.002, material="mpm")
    points = water()
    flow = STFLIP(points, points * 0, settings(0.002), rod=rod)
    m = flow.world.model.mpm
    labels = m.labels.numpy()
    assert np.bincount(labels).min() < 16
    assert not m.skin_count
    owner = flow.owner.numpy()
    impulse = np.zeros(flow.impulse.shape, np.float32)
    for field in np.unique(labels):
        particle = np.flatnonzero(labels == field)[0]
        sample = np.flatnonzero(owner == -2 - particle)[0]
        impulse[sample, 2] = 1e-6
        flow.impulse.copy_(impulse)
        before = m.v.numpy()
        flow._feedback(flow.impulse)
        dv = m.v.numpy() - before
        np.testing.assert_array_equal(dv[labels != field], 0)
        np.testing.assert_allclose(m.mass.numpy() @ dv, impulse[sample], atol=1e-11)
        impulse[sample] = 0


def test_radius_grazes_plate_edge_without_center_crossing():
    # Both endpoints clear the edge. The swept sphere touches it halfway.
    for gap in (0.0005, 0.0015):
        initial = np.array([[0.04 - gap, 0.147, 0.1216]])
        f = STFLIP(initial, [[0, 0, -0.8]], settings(0.004, jitter=0, flip=1, balanced=False),
                   simulation=solid(plate(True), 0.004))
        f.step()
        f.check()
        x = f.x.numpy()[0]
        if gap < f.settings.radius:
            assert x[0] < initial[0, 0] and x[2] > 0.12
            assert np.hypot(x[0] - 0.04, x[2] - 0.12) >= f.settings.radius - 1e-7
            impulse = f.impulse.numpy()[:, 0].sum()
            assert impulse > 0
            assert impulse == pytest.approx(-f.v.numpy()[0, 0] * 1000 * 0.004**3, abs=1e-9)
        else:
            assert x[0] == pytest.approx(initial[0, 0]) and x[2] < 0.12


@pytest.mark.parametrize("bins", [0, 64])
def test_wall_cells_match_swept_boxes(monkeypatch, bins):
    from types import SimpleNamespace

    from enjade.common import runtime as gpu
    from enjade.solver._schedule.policy import MeshBudget
    from enjade.solver._schedule.search import cell_queries

    # Force collisions in a 64-slot bucket and include a long moving face.
    q = np.array([[.045, .045, .045], [.049, .045, .045], [.045, .049, .045]], np.float32)
    prev = np.tile(q, (71, 1))
    now = prev.copy()
    now[-1] += [.044, .02, .03]
    tri = np.arange(len(q) * 71, dtype=np.int32).reshape(-1, 3)
    sim = solid(plate(True), 0.004)
    world = sim.world
    shape = (13, 11, 12)
    h, margin = .008, .005
    head = gpu.full(int(np.prod(shape)), -1, dtype="int32")
    links = gpu.empty((10000, 2), dtype="int32")
    counts = gpu.zeros(3, dtype="int32")
    monkeypatch.setattr(MeshBudget, "cell_frontier", lambda *args: (bins, 1))
    mesh = SimpleNamespace(preparation=world.preparation, rest=gpu.tensor(prev))
    for run in cell_queries(mesh, world.mesh_budget, gpu.tensor(tri), gpu.tensor(prev), gpu.tensor(now),
                            None, head, links, counts, shape, h, margin):
        run()
    expected = set()
    for i, face in enumerate(tri):
        both = np.vstack([prev[face], now[face]])
        lo = np.maximum(0, np.floor((both.min(0) - margin) / h).astype(int) + 1)
        hi = np.minimum(shape, np.floor((both.max(0) + margin) / h).astype(int) + 2)
        for x, y, z in itertools.product(*(range(a, b) for a, b in zip(lo, hi, strict=True))):
            expected.add((x + shape[0] * (y + shape[1] * z), i))
    assert counts.numpy().tolist() == [0, len(expected), 0]
    pairs = links.numpy()
    for cell, k in enumerate(head.numpy()):
        while k >= 0:
            i, k = pairs[k]
            expected.remove((cell, i))
    assert not expected


@pytest.mark.parametrize("wall", ["plane", "box", "sphere", "capsule", "cylinder", "convex", "particles", "mixed", "separate"])
def test_domain_boundary(wall):
    from contracts.scenes import fluid_scene
    from solver_helpers import apic_spin, dat_pair

    from enjade import (
        MPMCfg,
        MPMClay,
        MPMSettings,
        PlaneCfg,
        SceneCfg,
        Simulation,
        STFLIPCfg,
    )

    x = water(3)
    cfg = settings(.002, gravity=(0, 0, -9.81))
    scene = SceneCfg(fluids={"water": STFLIPCfg(positions=x, velocities=np.tile([0., 0., -5.], (len(x), 1)), settings=cfg)})
    if wall == "plane":
        scene.planes["floor"] = PlaneCfg(normal=(0, 0, 1), offset=.12)
    elif wall not in ("particles", "mixed", "separate"):
        slab, _ = dat_pair(wall, "mesh")
        slab.translation[:] = [.134, .134, .09 if wall == "capsule" else .10]
        scene.obstacles = (slab,)
    else:
        if wall != "particles":
            scene.mpm.update(fluid_scene("mixed").mpm)
        scene.mpm["clay2"] = MPMCfg(
            positions=np.indices((5, 5, 2)).reshape(3, -1).T * .006 + [.122, .122, .112],
            rest_volumes=.006**3, material=MPMClay(),
            fragments=np.ones(50, np.int32) if wall == "separate" else None,
            settings=MPMSettings(nodes=24, spacing=.012, dt=cfg.dt, sweeps=5))
    sim = Simulation(scene)
    assert sim.capture_run().launch(3).result()["error"] == 0
    flow = sim.world.flow
    flow.check()
    faces = flow.tri.numpy()
    assert (np.diff(np.sort(faces, axis=1), axis=1) > 0).all()
    if wall == "separate":
        assert sim.world.has_mesh_contact_pairs()
        m = sim.world.model.mpm
        np.testing.assert_array_equal(m.skin_labels.numpy()[:len(m.point_ids)], 1)
        np.testing.assert_array_equal(m.skin_labels.numpy()[len(m.point_ids):], 0)
    if wall == "mixed":
        # The skin must remain visible to the fluid, with no internal VT/EE search.
        assert len(flow.tri) > 8 * len(sim.world.model.mpm.point_ids)
        assert len(flow.skin_ids) == sim.world.model.mpm.surface - flow.shell_count
        assert not sim.world.has_mesh_contact_pairs()
        assert not sim.world.tree_specs
        m = sim.world.model.mpm
        np.testing.assert_allclose(m.embedding_state.positions.numpy()[:len(m.point_ids)],
                                   m.x.numpy()[m.point_ids], atol=1e-6)
    if wall == "plane":
        assert flow.x.numpy()[:, 2].min() >= .12099
    elif scene.obstacles:
        assert sim.world.body_velocity.numpy()[0, 2] < -.06
    else:
        assert sim.world.model.mpm.v.numpy()[:, 2].min() < -.06
    if flow.shell_count:
        # A zero-resultant couple must survive transfer to the APIC spin.
        from enjade.common import runtime as gpu

        m = sim.world.model.mpm
        ids = np.arange(len(m.x)) if m.point_ids is None else m.point_ids
        first = len(flow.now) - 6 * len(ids)
        offsets = flow.now.numpy()[first:].reshape(-1, 6, 3) - m.x.numpy()[ids, None]
        impulse = np.zeros(flow.now.shape, np.float32)
        load = impulse[first:].reshape(-1, 6, 3)
        load[:, :3] = np.roll(np.eye(3), 1, axis=1) * 1.e-5
        load[:, 3:] = -load[:, :3]
        # Superpose translation on alternating samples. Other materials
        # in the same grid must receive neither impulse nor spin.
        load[1::2] += np.array([1., -2., 3.], np.float32) * 1.e-6
        before = m.G.numpy().astype(float)
        v = m.v.numpy()
        flow.impulse.copy_(gpu.tensor(impulse))
        flow._feedback(flow.impulse)
        linear = np.zeros_like(v)
        angular = np.zeros_like(v)
        linear[ids] = load.sum(1)
        angular[ids] = np.cross(offsets, load).sum(1)
        mass = m.mass.numpy()
        np.testing.assert_allclose((m.v.numpy() - v) * mass[:, None], linear, atol=2e-10)
        delta = (m.G.numpy() - before).reshape(-1, 3, 3)
        spin = apic_spin(m.x.numpy().astype(float), delta, mass, m.settings.spacing)
        np.testing.assert_allclose(spin, angular, atol=2e-11)
        np.testing.assert_allclose(delta + delta.transpose(0, 2, 1), 0., atol=2e-5)


@pytest.mark.parametrize("plane", [False, True])
def test_zero_radius_keeps_other_boundaries(plane):
    from dataclasses import replace

    from contracts.scenes import fluid_scene

    from enjade import PlaneCfg, Simulation

    scene = fluid_scene("none")
    clay = fluid_scene("mixed").mpm["clay"]
    scene.mpm["points"] = replace(clay, surface=None, settings=replace(clay.settings, particle_radius_ratio=0))
    if plane:
        scene.planes["floor"] = PlaneCfg(normal=(0, 0, 1), offset=.12)
    sim = Simulation(scene)
    assert len(sim.world.flow.tri) == 2 * int(plane)
    assert sim.capture_run().launch(2).result()["error"] == 0
