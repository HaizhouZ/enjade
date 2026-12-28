"""Independent geometry and end-to-end checks of particle contact."""

import numpy as np
import pytest
from contracts.scenes import impact_tet
from solver_helpers import apic_spin, seed_crack

from enjade import (
    ContactSettings,
    Model,
    Plasticity,
    ShellMaterial,
    Simulation,
    SimulationCfg,
)
from enjade.aot.dispatch import programs
from enjade.common import runtime as gpu
from enjade.model.particles import MPMAlgo, MPMClay, MPMSettings


def test_interpolation_is_affine_and_continuous():
    rng = np.random.default_rng(343)
    x = rng.uniform(0.1, 0.6, (100, 3)).astype(np.float32)
    x[:4] = [
        [0.2299999, 0.23, 0.25],
        [0.2300001, 0.23, 0.25],
        [0.2999999, 0.22, 0.25],
        [0.3000001, 0.22, 0.25],
    ]
    q = gpu.tensor(x)
    ids = gpu.empty((len(x), 4), dtype="int32")
    weights = gpu.empty((len(x), 4))
    status = gpu.zeros(1, dtype="int32")
    programs().model.mpm_solver.embedding(True)(
        q.as_cute(1),
        ids.as_cute(1),
        weights.as_cute(1),
        status.as_cute(0),
        8,
        0.1,
        1,
        gpu.current_stream().native_handle,
    )
    assert status.item() == 0
    w, idx = weights.numpy(), ids.numpy()
    assert w.min() >= 0
    np.testing.assert_allclose(w.sum(1), 1, atol=2e-7)
    grid = np.indices((8, 8, 8)).reshape(3, -1).T * 0.1
    np.testing.assert_allclose(np.einsum("nk,nki->ni", w, grid[idx]), x, atol=1e-7)
    nodal = rng.normal(size=grid.shape)
    interpolated = np.einsum("nk,nki->ni", w, nodal[idx])
    np.testing.assert_allclose(interpolated[:4:2], interpolated[1:4:2], atol=2e-5)


def coupled(model, m):
    model.add_mpm(m)
    return _simulation(model, m)


def _simulation(model, m):
    sim = Simulation(
        model,
        cfg=SimulationCfg(
            dt=m.settings.dt, gravity=m.settings.gravity, sweeps=m.settings.sweeps
        ),
    )
    sim.enable_graph()
    return sim


@pytest.mark.parametrize("solid", [False, True])
@pytest.mark.parametrize("speed", [1.0, 10.0, 25.0])
def test_thin_wall_no_tunneling(solid, speed):
    q = impact_tet()
    c = ContactSettings(margin=0.003, friction=0.0)
    if solid:
        model = Model.mesh(
            q,
            tets=[[0, 2, 1, 3]],
            pinned=range(4),
            contact=c,
            plasticity=Plasticity(yield_strain=0.05),
        )
    else:
        model = ShellMaterial().create_model(
            q[:3], [[0, 1, 2]], pinned_vertices=range(3), contact=c
        )
    settings = MPMSettings(nodes=13, spacing=0.05, boundary=1, gravity=(0, 0, 0))
    m = MPMAlgo(
        [[0.3, 0.28, 0.219]],
        [0.01**3],
        [[0, 0, -speed]],
        settings=settings,
        material=MPMClay(density=1000),
    )
    sim = coupled(model, m)
    thickness = model.data.collision_thickness.numpy()
    assert not thickness[: m.nodes].any()
    assert thickness[m.nodes] == pytest.approx(0.005)
    gap = []
    for _ in range(16):
        sim.step()
        np.testing.assert_array_equal(m.embedding_state.positions.numpy(), m.x.numpy())
        gap.append(m.x.numpy()[0, 2] - 0.2)
    assert 0.005 + thickness[-1] - 1e-6 <= min(gap) < 0.0065


def test_moving_tet_reacts_and_yields():
    q = impact_tet()
    model = Model.mesh(
        q,
        tets=[[0, 2, 1, 3]],
        mass=0.01,
        solid=(1e4, 0.3, 0),
        contact=ContactSettings(margin=0.003, friction=0.0),
        plasticity=Plasticity(yield_strain=1e-5),
    )
    m = MPMAlgo(
        [[0.3, 0.24, 0.219]],
        [0.01**3],
        [[0, 0, -10]],
        settings=MPMSettings(nodes=13, spacing=0.05, boundary=1, gravity=(0, 0, 0)),
        material=MPMClay(density=1000),
    )
    sim = coupled(model, m)
    world = sim.worlds[0]
    before = world.reference_snapshot()["tet_poses"]
    for _ in range(16):
        sim.step()
        p = world.positions()[m.fem_offset : m.fem_offset + 4]
        normal = np.cross(p[1] - p[0], p[2] - p[0])
        gap = (m.x.numpy()[0] - p[0]) @ normal / np.linalg.norm(normal)
        assert gap >= 0.005 - 1e-6
    assert (p - q)[:, 2].mean() < -0.001
    assert np.max(abs(world.reference_snapshot()["tet_poses"] - before)) > 1e-4


def test_sparse_default_grid_and_uniform_translation():
    q = np.indices((8, 8, 8)).reshape(3, -1).T * 0.013 + 0.42
    settings = MPMSettings(gravity=(0, 0, 0))
    v = np.broadcast_to([0.1, -0.2, 0.03], q.shape).copy()
    m = MPMAlgo(q, 0.013**3, v, material=MPMClay(density=1000), settings=settings)
    model = Model.mesh([], mpm=m)
    sim = Simulation(
        model, cfg=SimulationCfg(dt=settings.dt, gravity=settings.gravity)
    )
    matrix = sim._solvers[0].assembly.data
    assert matrix.metadata.shape[0] < m.nodes**2 // 20
    for _ in range(3):
        sim.step()
    np.testing.assert_allclose(m.x.numpy(), q + 3 * settings.dt * v, atol=1e-6)
    assert m.status.item() == 0


def test_compaction_keeps_free_angular_rows(mpm_scenes):
    # The angular diagonal moves left of solver_soft as soon as the grid
    # compacts. With no torque its translation cross-block can be zero.
    m, sim, _, _ = mpm_scenes.make_scene(dynamic=True)
    sim.enable_graph()
    w = sim.worlds[0]
    for _ in range(64):
        sim.step()
        slab_top = w.positions()[w.model.soft_vertex_count :, 2].max()
        assert m.x.numpy()[:, 2].min() > slab_top
    assert -0.05 < w.body_velocity.numpy()[0, 2] < -0.03


@pytest.mark.usefixtures("both_transfers")
def test_particle_contact_preserves_force_arm():
    """Dependent point forces must act at the sample, including off grid planes."""
    cfg = MPMSettings(nodes=17, spacing=.04, dt=.002, gravity=(0, 0, 0))
    rng = np.random.default_rng(156)
    x = rng.uniform(0.25, 0.38, size=(32, 3))
    x[:3] = [[0.26, 0.26, 0.26], [0.32, 0.28, 0.32], [0.275, 0.33, 0.362]]
    m = MPMAlgo(x, 0.006**3, settings=cfg, material=MPMClay())
    sim = _simulation(Model.mesh([], mpm=m), m)
    force = rng.normal(size=x.shape)
    for _ in range(2):
        x0 = m.x.numpy().astype(float)
        sim.step()
        m.check()
        w = m.embedding_state.weights.numpy().astype(float)
        ids = m.embedding_state.ids.numpy()
        xyz = np.stack(np.unravel_index(ids, (cfg.nodes,) * 3), axis=-1) * cfg.spacing
        # Torque about the sample is zero for each individual point load.
        torque = np.cross(xyz - x0[:, None], w[:, :, None] * force[:, None]).sum(1)
        np.testing.assert_allclose(torque, 0, atol=1e-7)
        np.testing.assert_allclose(w.sum(1), 1, atol=2e-7)


@pytest.mark.usefixtures("both_transfers")
def test_free_affine_spin_in_separate_fields():
    """A spinning material has a nonzero APIC gradient even on the first step."""
    cfg = MPMSettings(
        nodes=23,
        spacing=0.02,
        dt=0.002,
        gravity=(0, 0, 0),
        field_capacity=2,
        active_node_capacity=2048,
    )
    dx = (np.indices((6, 5, 4)).reshape(3, -1).T - [2.5, 2, 1.5]) * 0.01
    x = np.vstack([dx + [0.156, 0.205, 0.207], dx + [0.274, 0.224, 0.207]])
    labels = np.repeat([0, 1], len(dx))
    axis = np.array([1.1, -0.8, 2.0])
    velocity = np.cross(axis, dx)
    v = np.vstack([velocity, -velocity])
    m = MPMAlgo(x, 0.01**3, v, settings=cfg, material=MPMClay(), fragments=labels)
    grad = np.cross(axis, np.eye(3)).T
    m.G.copy_((1 - 2 * labels[:, None]) * grad.reshape(1, 9))
    sim = _simulation(Model.mesh([], mpm=m), m)
    reference = np.cross(dx, velocity).mean(0)
    for _ in range(12):
        sim.step()
        m.check()
        for i in range(2):
            q = m.x.numpy()[labels == i].astype(float)
            u = m.v.numpy()[labels == i].astype(float)
            spin = np.cross(q - q.mean(0), u).mean(0)
            drift = np.linalg.norm(spin - (1 - 2 * i) * reference)
            assert drift < 0.01 * np.linalg.norm(reference)


def angular_terms(x, v, G, mass, spacing):
    """Intrinsic orbital and affine momenta at the next P2G, before contacts."""
    center = np.average(x, axis=-2, weights=mass)
    orbital = np.cross(x - center[..., None, :], mass[:, None] * v).sum(-2)
    return orbital, apic_spin(x, G, mass, spacing).sum(-2)


@pytest.mark.usefixtures("both_transfers")
def test_reported_angular_momentum_matches_grid():
    """Compare the audit's affine contribution with actual P2G nodal momenta."""

    cfg = MPMSettings(nodes=17, spacing=.04, dt=.002, gravity=(0, 0, 0))
    rng = np.random.default_rng(389)
    x = rng.uniform(0.24, 0.4, (32, 3))
    volume = rng.uniform(0.5, 1.5, len(x)) * 0.01**3
    m = MPMAlgo(x, volume, settings=cfg, material=MPMClay())
    m.G.copy_(rng.normal(size=(len(x), 9)))
    sim = _simulation(Model.mesh([], mpm=m), m)
    assembly = sim._solvers[0].assembly
    for stage in assembly.transfer_in:
        stage()
    m.check()
    mass = m.mass.numpy().astype(float).reshape(-1)
    x = m.x.numpy().astype(float)
    orbital, affine = angular_terms(
        x, m.v.numpy(), m.G.numpy().reshape(-1, 3, 3), mass, cfg.spacing
    )
    ids = assembly.grid.grid_ids.numpy().reshape(-1)
    ids = ids[ids >= 0]
    nodes = np.stack(np.unravel_index(ids, (cfg.nodes,) * 3), axis=-1) * cfg.spacing
    weights = m.grid_mass.numpy().reshape(-1)[ids].astype(float)
    np.testing.assert_allclose(weights.sum(), mass.sum(), rtol=1e-6)
    center = np.average(x, axis=0, weights=mass)
    momentum = weights[:, None] * m.target.numpy()[ids]
    observed = np.cross(nodes - center, momentum).sum(0)
    np.testing.assert_allclose(observed, orbital + affine, rtol=1e-5, atol=1e-10)

@pytest.mark.usefixtures("both_transfers")
@pytest.mark.parametrize("reserve", [1, 2])
def test_cut_preserves_affine_grid_momentum_and_strain_rate(reserve):
    """Sample the actual compact P2G with two unequal sides and nonuniform G."""
    from enjade import Topology

    cfg = MPMSettings(
        nodes=17,
        spacing=0.04,
        dt=0.002,
        gravity=(0, 0, 0),
        field_capacity=reserve,
    )
    rng = np.random.default_rng(311)
    q = (np.indices((5, 4, 3)).reshape(3, -1).T) * 0.012 + [0.269, 0.27, 0.27]
    vol = rng.uniform(0.6, 1.4, len(q)) * (0.009**3)
    m = MPMAlgo(q, vol, settings=cfg, material=MPMClay())
    sim = _simulation(Model.mesh([], mpm=m), m)
    grad = rng.normal(size=(len(q), 3, 3))
    grad[:, 0, 1] += 3
    grad[:, 1, 0] -= 3
    m.G.copy_(grad.reshape(-1, 9))
    from solver_helpers import assert_affine_transfer

    def measure():
        material = sim.world.model.mpm
        assembly = sim._solvers[0].assembly
        for stage in assembly.transfer_in:
            stage()
        material.check()
        ids = assembly.grid.grid_ids.numpy().ravel()
        ids = ids[ids >= 0]
        x = (
            np.stack(np.unravel_index(ids % (cfg.nodes**3), (cfg.nodes,) * 3), axis=-1)
            * cfg.spacing
        )
        weights = material.grid_mass.numpy().ravel()[ids].astype(float)
        np.testing.assert_allclose(
            weights.sum(), material.mass.numpy().sum(), rtol=1e-6
        )
        pv = weights[:, None] * material.target.numpy()[ids]
        return np.cross(x - 0.3, pv).sum(0)

    reference = measure()
    event = seed_crack(Topology(sim), [0.29, 0.30, 0.30], [1, 0, 0], gap=0.014, material="mpm")
    assert event is not None
    new = sim.world.model.mpm
    observed = measure()
    np.testing.assert_allclose(observed, reference, rtol=1e-5, atol=1e-11)
    after = new.G.numpy().reshape(-1, 3, 3).astype(float)
    assert_affine_transfer(m, new)
    np.testing.assert_array_equal(new.F.numpy(), m.F.numpy())
    np.testing.assert_array_equal(new.v.numpy(), m.v.numpy())
    sim.step()
    new.check()
    sim.reset([0])
    np.testing.assert_array_equal(new.G.numpy().reshape(-1, 3, 3), after)


def test_particle_frontier_preserves_impact(mpm_scenes, monkeypatch):
    from enjade.solver._schedule.policy import MeshBudget

    def run():
        # The near patch strikes the tetrahedron while the second patch
        # remains outside the root box. Compare both sides of the impact.
        m, sim = mpm_scenes.local_scene(True, n=8, speed=4)
        sim.enable_graph()
        for _ in range(4):
            sim.step()
        m.check()
        return m.x.numpy(), m.v.numpy(), sim.world.positions()[m.fem_offset:]

    actual = run()
    monkeypatch.setattr(MeshBudget, "particle_frontier", staticmethod(lambda m: False))
    reference = run()
    for a, b in zip(actual, reference, strict=True):
        np.testing.assert_allclose(a, b, atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("skin_first", [False, True])
def test_mixed_field_contact(skin_first):
    """Adding an unrelated skin cannot disable the exposed particle pair."""
    from dataclasses import replace

    from contracts.scenes import fluid_scene

    from enjade import SceneCfg

    shell = fluid_scene("mixed").mpm["clay"]
    points = replace(shell, positions=np.array([[.10, .12, .12], [.105, .12, .12]]),
                     fragments=np.array([1, 2]), surface=None)
    specs = {"points": points, "skin": shell}
    if skin_first:
        specs = dict(reversed(specs.items()))
    sim = Simulation(SceneCfg(mpm=specs))
    sim.step()
    m = sim.world.model.mpm
    m.check()
    vx = m.v.numpy()[m.point_ids, 0]
    assert vx[0] < -.001 and vx[1] > .001, vx
    np.testing.assert_allclose(vx.sum(), 0., atol=2e-5)
