"""Independent geometry and end-to-end checks of particle contact."""

import mpm_scenes
import numpy as np
import pytest
from contracts.scenes import impact_tet
from solver_helpers import apic_spin, grid_masses, grid_sim

import enjade as ej
from enjade import ContactSettings, Model, Plasticity, ShellMaterial
from enjade.api import _compile
from enjade.backend import runtime as gpu
from enjade.backend.aot.dispatch import programs
from enjade.domains.mpm.particles import MPMAlgo, MPMClay, MPMSettings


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
    programs().domains.mpm.mpm_state.kernel.embedding(
        q.as_cute(1),
        ids.as_cute(1),
        weights.as_cute(1),
        8,
        0.1,
        1,
        status.cute_flat,
        gpu.current_stream().native_handle,
    )
    assert status.item() == 0
    w, idx = weights.numpy(expected=np.float32), ids.numpy(expected=np.int32)
    assert w.min() >= 0
    np.testing.assert_allclose(w.sum(1), 1, atol=2e-7)
    grid = np.indices((8, 8, 8)).reshape(3, -1).T * 0.1
    np.testing.assert_allclose(np.einsum("nk,nki->ni", w, grid[idx]), x, atol=1e-7)
    nodal = rng.normal(size=grid.shape)
    interpolated = np.einsum("nk,nki->ni", w, nodal[idx])
    np.testing.assert_allclose(interpolated[:4:2], interpolated[1:4:2], atol=2e-5)


def projectile(model: Model, y: float, speed: float):
    m = MPMAlgo(
        [[0.3, y, 0.219]],
        [0.01**3],
        [[0, 0, -speed]],
        settings=MPMSettings(nodes=13, spacing=0.05, boundary=1, gravity=(0, 0, 0)),
        material=MPMClay(density=1000),
    )
    _compile.attach_mpm(model, m)
    m, sim = grid_sim(m, model)
    sim.enable_graph()
    return m, sim


@pytest.mark.parametrize("solid", [False, True])
@pytest.mark.parametrize("speed", [1.0, 10.0, 25.0])
def test_thin_wall_no_tunneling(solid: bool, speed: float):
    q = impact_tet()
    c = ContactSettings(margin=0.003, friction=0.0)
    if solid:
        model = ej.SceneCfg(
            fem=ej.MeshCfg(
                positions=q,
                tets=[[0, 2, 1, 3]],
                pinned=range(4),
                plasticity=Plasticity(yield_strain=0.05),
            ),
            contact=c,
        ).to_model()
    else:
        model = _compile.shell(
            ShellMaterial(), q[:3], [[0, 1, 2]], pinned_vertices=range(3), contact=c
        )
    m, sim = projectile(model, 0.28, speed)
    assert isinstance(model.data.collision_thickness, gpu.Tensor)
    thickness = model.data.collision_thickness.numpy(expected=np.float32)
    assert not thickness[: m.nodes].any()
    assert thickness[m.nodes] == pytest.approx(0.005)
    gap: list[float] = []
    for _ in range(16):
        sim.step()
        np.testing.assert_array_equal(
            m.embedding_state.positions.numpy(expected=np.float32),
            m.x.numpy(expected=np.float32),
        )
        gap.append(m.x.numpy(expected=np.float32)[0, 2] - 0.2)
    assert 0.005 + thickness[-1] - 1e-6 <= min(gap) < 0.0065


def test_moving_tet_reacts_and_yields():
    q = impact_tet()
    model = ej.SceneCfg(
        fem=ej.MeshCfg(
            positions=q,
            tets=[[0, 2, 1, 3]],
            mass=0.01,
            solid=(10000.0, 0.3, 0),
            plasticity=Plasticity(yield_strain=1e-05),
        ),
        contact=ContactSettings(margin=0.003, friction=0.0),
    ).to_model()
    m, sim = projectile(model, 0.24, 10)
    world = sim.worlds[0]
    p = world.positions()[m.fem_offset : m.fem_offset + 4]
    before = world.reference_snapshot()["tet_poses"]
    for _ in range(16):
        sim.step()
        p = world.positions()[m.fem_offset : m.fem_offset + 4]
        normal = np.cross(p[1] - p[0], p[2] - p[0])
        gap = (
            (m.x.numpy(expected=np.float32)[0] - p[0]) @ normal / np.linalg.norm(normal)
        )
        assert gap >= 0.005 - 1e-6
    assert (p - q)[:, 2].mean() < -0.001
    assert np.max(abs(world.reference_snapshot()["tet_poses"] - before)) > 1e-4


def test_sparse_default_grid_and_uniform_translation():
    q = np.indices((8, 8, 8)).reshape(3, -1).T * 0.013 + 0.42
    settings = MPMSettings(gravity=(0, 0, 0))
    v = np.broadcast_to([0.1, -0.2, 0.03], q.shape).copy()
    m = MPMAlgo(q, 0.013**3, v, material=MPMClay(density=1000), settings=settings)
    m, sim = grid_sim(m)
    matrix = mpm_scenes.grid_assembly(sim).data
    assert matrix.metadata.shape[0] < m.nodes**2 // 20
    for _ in range(3):
        sim.step()
    np.testing.assert_allclose(
        m.x.numpy(expected=np.float32), q + 3 * settings.dt * v, atol=1e-6
    )
    assert m.status.item() == 0


@pytest.mark.usefixtures("both_transfers")
def test_particle_contact_preserves_force_arm():
    """Dependent point forces must act at the sample, including off grid planes."""
    cfg = MPMSettings(nodes=17, spacing=0.04, dt=0.002, gravity=(0, 0, 0))
    rng = np.random.default_rng(156)
    x = rng.uniform(0.25, 0.38, size=(32, 3))
    x[:3] = [[0.26, 0.26, 0.26], [0.32, 0.28, 0.32], [0.275, 0.33, 0.362]]
    m = MPMAlgo(x, 0.006**3, settings=cfg, material=MPMClay())
    m, sim = grid_sim(m)
    sim.enable_graph()
    force = rng.normal(size=x.shape)
    for _ in range(2):
        x0 = m.x.numpy(expected=np.float32).astype(float)
        sim.step()
        m.check()
        w = m.embedding_state.weights.numpy(expected=np.float32).astype(float)
        ids = m.embedding_state.ids.numpy(expected=np.int32)
        xyz = np.stack(np.unravel_index(ids, (cfg.nodes,) * 3), axis=-1) * cfg.spacing
        # Torque about the sample is zero for each individual point load.
        torque = np.cross(xyz - x0[:, None], w[:, :, None] * force[:, None]).sum(1)
        np.testing.assert_allclose(torque, 0, atol=1e-7)
        np.testing.assert_allclose(w.sum(1), 1, atol=2e-7)


@pytest.mark.usefixtures("both_transfers")
def test_free_affine_spin_in_disjoint_stencils():
    """A spinning material has a nonzero APIC gradient even on the first step."""
    cfg = MPMSettings(
        nodes=23,
        spacing=0.02,
        dt=0.002,
        gravity=(0, 0, 0),
        active_node_capacity=2048,
    )
    dx = (np.indices((6, 5, 4)).reshape(3, -1).T - [2.5, 2, 1.5]) * 0.01
    x = np.vstack([dx + [0.156, 0.205, 0.207], dx + [0.274, 0.224, 0.207]])
    labels = np.repeat([0, 1], len(dx))
    axis = np.array([1.1, -0.8, 2.0])
    velocity = np.cross(axis, dx)
    v = np.vstack([velocity, -velocity])
    m = MPMAlgo(x, 0.01**3, v, settings=cfg, material=MPMClay())
    grad = np.cross(axis, np.eye(3)).T
    m, sim = grid_sim(m)
    m.G.copy_((1 - 2 * labels[:, None]) * grad.reshape(1, 9))
    sim.enable_graph()
    reference = np.cross(dx, velocity).mean(0)
    for _ in range(12):
        sim.step()
        m.check()
        for i in range(2):
            q = m.x.numpy(expected=np.float32)[labels == i].astype(float)
            u = m.v.numpy(expected=np.float32)[labels == i].astype(float)
            spin = np.cross(q - q.mean(0), u).mean(0)
            drift = np.linalg.norm(spin - (1 - 2 * i) * reference)
            assert drift < 0.01 * np.linalg.norm(reference)


@pytest.mark.usefixtures("both_transfers")
@pytest.mark.parametrize("lattice", [False, True], ids=["cloud", "lattice"])
def test_affine_grid_momentum(lattice: bool):
    """Check the independent APIC moment against the actual compact P2G."""
    cfg = MPMSettings(nodes=17, spacing=0.04, dt=0.002, gravity=(0, 0, 0))
    rng = np.random.default_rng(311 if lattice else 389)
    if lattice:
        q = np.indices((5, 4, 3)).reshape(3, -1).T * 0.012 + [0.269, 0.27, 0.27]
        volume = rng.uniform(0.6, 1.4, len(q)) * 0.009**3
    else:
        q = rng.uniform(0.24, 0.4, (32, 3))
        volume = rng.uniform(0.5, 1.5, len(q)) * 0.01**3
    m = MPMAlgo(q, volume, settings=cfg, material=MPMClay())
    grad = rng.normal(size=(len(q), 3, 3))
    if lattice:
        grad[:, 0, 1] += 3
        grad[:, 1, 0] -= 3
    m, sim = grid_sim(m)
    m.G.copy_(grad.reshape(-1, 9))
    sim.enable_graph()
    center = (
        0.3
        if lattice
        else np.average(
            m.x.numpy(expected=np.float32).astype(float),
            axis=0,
            weights=m.mass.numpy(expected=np.float32),
        )
    )

    def measure():
        material, assembly = sim.mpm, mpm_scenes.grid_assembly(sim)
        assert material is not None
        for stage in assembly.transfer_in:
            stage()
        material.check()
        ids = assembly.grid.grid_ids.numpy(expected=np.int32).ravel()
        ids = ids[ids >= 0]
        nodes = (
            np.stack(np.unravel_index(ids % cfg.nodes**3, (cfg.nodes,) * 3), axis=-1)
            * cfg.spacing
        )
        weights = grid_masses(sim)
        mass = material.mass.numpy(expected=np.float32).astype(float)
        np.testing.assert_allclose(weights.sum(), mass.sum(), rtol=1e-6)
        pv = weights[:, None] * material.grid_v.numpy(expected=np.float32)[: len(ids)]
        observed = np.cross(nodes - center, pv).sum(0)
        x = material.x.numpy(expected=np.float32).astype(float)
        spin = apic_spin(
            x,
            material.G.numpy(expected=np.float32).reshape(-1, 3, 3),
            mass,
            cfg.spacing,
        )
        expected = (
            np.cross(x - center, mass[:, None] * material.v.numpy(expected=np.float32))
            + spin
        )
        np.testing.assert_allclose(observed, expected.sum(0), rtol=1e-5, atol=1e-10)
        return observed

    measure()


def test_particle_frontier_preserves_impact(monkeypatch: pytest.MonkeyPatch):
    from enjade.core.budget import MeshBudget

    def run():
        # The near patch strikes the tetrahedron while the second patch
        # remains outside the root box. Compare both sides of the impact.
        m, sim = mpm_scenes.local_scene(True, n=8, speed=4)
        sim.enable_graph()
        for _ in range(4):
            sim.step()
        m.check()
        return (
            m.x.numpy(expected=np.float32),
            m.v.numpy(expected=np.float32),
            sim.world.positions()[m.fem_offset :],
        )

    actual = run()

    def disabled(m: MPMAlgo):
        return False

    monkeypatch.setattr(MeshBudget, "particle_frontier", staticmethod(disabled))
    reference = run()
    for a, b in zip(actual, reference, strict=True):
        np.testing.assert_allclose(a, b, atol=1e-4, rtol=1e-4)
