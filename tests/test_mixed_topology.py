import numpy as np
import pytest
from enjade import Topology, CosseratMaterial, Simulation, Model, SimulationCfg
from enjade.model.particles import MPMAlgo, MPMSettings, MPMClay
from enjade.solver.rod import CudaRod


def _mixed_bundle(shell=False, reserve=1, clearance=0.0):
    from enjade import Plasticity, FiberMaterial

    q = np.vstack([np.zeros(3), np.eye(3) * 0.053]) + [0.24, 0.18, 0.2]
    if shell:
        q[3] = q[1] + q[2] - q[0]
        mesh = FiberMaterial().create_model(
            q,
            [[0, 1, 2], [1, 3, 2]],
            direction=[1, 0, 0],
            plasticity=Plasticity(fiber_yield=(0.02, 0.02), yield_angle=0.01),
        )
    else:
        mesh = Model.mesh(
            q,
            tets=[[0, 1, 2, 3]],
            mass=0.01,
            plasticity=Plasticity(yield_stress=1000, hardening=100),
        )
    rod = CosseratMaterial().create_rod(
        np.linspace([0.19, 0.33, 0.27], [0.37, 0.33, 0.27], 13)
    )
    cfg = MPMSettings(
        nodes=17,
        spacing=0.04,
        dt=0.002,
        gravity=(0, 0, 0),
        sweeps=5,
        field_capacity=reserve,
    )
    x = (np.indices((4, 4, 4)).reshape(3, -1).T - 1.5) * 0.01 + [0.26, 0.45, 0.31]
    x[:, 0] += np.sign(x[:, 0] - 0.26) * clearance / 2
    m = MPMAlgo(x, 0.01**3, settings=cfg, material=MPMClay())
    r = CudaRod(rod, cfg.dt, mesh=mesh, mpm_skin=(m, None, None))
    r.set_load(gravity=0, forces=[0, 0.0001, 0])
    r.step()
    r.download()
    return r


@pytest.mark.parametrize("shell", [False, True])
def test_mixed_bundle_material_sequence(shell):
    r = _mixed_bundle(shell)
    top = Topology(r)
    graph = r.graph
    w = r.simulation.world
    m = w.model.mpm
    particles = m.x.numpy()
    tube = r.vertices.copy()
    load = w.force.numpy()
    load[-1, 1] = 0.001
    w.set_forces(load)
    assert top.cut(
        [0.26, 0.20, 0.22], [1, 0, 0], radius=0.05, gap=0.004, material="fem"
    )
    assert r.graph is not graph
    with pytest.raises(RuntimeError, match="invalidated"):
        graph.replay()
    r.download()
    np.testing.assert_array_equal(r.vertices, tube)
    w = r.simulation.world
    np.testing.assert_array_equal(w.model.mpm.x.numpy(), particles)
    np.testing.assert_allclose(w.force.numpy().sum(0), load.sum(0), atol=1e-9)
    assert len(w.positions()) > len(load)
    r.step()
    r.download()
    w = r.simulation.world
    tail = w.positions()[w.model.mpm.fem_offset :]
    refs = w.reference_snapshot()
    assert top.cut([0.26, 0.45, 0.31], [1, 0, 0], gap=0.004, material="mpm")
    w = r.simulation.world
    assert w.model.mpm.fragment_count == 2
    assert w.model.mpm.fem_offset == r.offset
    np.testing.assert_array_equal(w.positions()[r.offset :], tail)
    for key, v in refs.items():
        np.testing.assert_array_equal(w.reference_snapshot()[key], v)
    r.step()
    r.download()
    w = r.simulation.world
    mesh = w.positions()[r.offset + r.k * r.n :]
    points = w.model.mpm.x.numpy()
    assert top.cut(
        [0.267, 0.33, 0.27], [1, 0, 0], radius=0.01, gap=0.004, material="rod"
    )
    w = r.simulation.world
    np.testing.assert_array_equal(w.positions()[r.offset + r.k * r.n :], mesh)
    np.testing.assert_array_equal(w.model.mpm.x.numpy(), points)
    assert [e.material for e in top.events] == ["fem", "mpm", "rod"]
    assert top.events[0].before == 4 and top.events[0].after == len(mesh)
    assert [(e.before, e.after) for e in top.events[1:]] == [(1, 2), (1, 2)]
    r.step()
    r.download()
    w.model.mpm.check()
    assert r.frames == 4 and r.fit_error < 1e-5
    r.reset()
    r.step()
    r.download()
    assert len(r.rods) == 2 and r.simulation.world.model.mpm.fragment_count == 2


@pytest.mark.parametrize("reserve", [1, 2])
def test_mixed_bundle_section_grid(reserve):
    r = _mixed_bundle(reserve=reserve, clearance=0.008)
    graph = r.graph
    top = Topology(r)
    assert top.cut([0.26, 0.45, 0.31], [1, 0, 0], material="mpm", gap=0)
    assert (r.graph is graph) == (reserve == 2)
    sim = r.simulation
    m = sim.world.model.mpm
    report = sim.dat_report()
    assert report["lp_coordinates"] == "unit"
    assert report["section_projection"] and report["grid_preclip"]
    assert m.fields == 2
    x = m.x.numpy()
    sign = np.sign(x[:, 0] - 0.26)
    v = np.zeros_like(x)
    v[:, 0] = -sign * 0.8
    m.v.copy_(v)
    closest = np.inf
    for _ in range(8):
        r.step()
        r.download()
        m.check()
        closest = min(closest, np.min(sign * (m.x.numpy()[:, 0] - x[:, 0])))
        assert r.fit_error < 1e-5
        assert np.min(sign * (m.x.numpy()[:, 0] - 0.26)) > 0
    assert closest < -0.001


def _closed_skin_system(monkeypatch, bundle):
    from pathlib import Path

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "examples"))
    from stflip_suite import mixture

    system = mixture(0.002)
    if not bundle:
        m, points, faces = system._options["mpm_skin"]
        model = system._options["mesh"].clone()
        model.add_mpm(
            MPMAlgo(m.x, m.volume, settings=m.settings, material=m.material),
            points,
            faces,
        )
        system = Simulation(model, cfg=SimulationCfg(dt=0.002, gravity=(0, 0, 0)))
        system.enable_graph()

    def world():
        return (system.simulation if bundle else system).world

    return system, world


@pytest.mark.parametrize("bundle", [False, True])
def test_mixed_bundle_closed_skin(monkeypatch, bundle):
    import trimesh

    system, world = _closed_skin_system(monkeypatch, bundle)
    system.step()
    top = Topology(system)
    graph = system.graph
    with pytest.raises(ValueError, match="positive opening"):
        top.cut([0.113, 0, 0], [1, 0, 0], gap=0, material="mpm")
    assert system.graph is graph and not top.events
    for axis, value in ((0, 0.113), (1, 0.071)):
        old = world()
        m = old.model.mpm
        tail = old.positions()[m.fem_offset :]
        v = old.velocities()[m.fem_offset :]
        assert top.cut(
            np.eye(3)[axis] * value, np.eye(3)[axis], gap=0.002, material="mpm"
        )
        w = world()
        new = w.model.mpm
        np.testing.assert_array_equal(w.positions()[new.fem_offset :], tail)
        np.testing.assert_array_equal(w.velocities()[new.fem_offset :], v)
        np.testing.assert_array_equal(new.F.numpy(), m.F.numpy())
        faces = w.model.surface_triangles.numpy()
        faces = faces[faces[:, 0] < new.fem_offset] - new.nodes
        points = new.embedding_state.positions.numpy()
        skin = trimesh.Trimesh(points, faces, process=False)
        assert skin.is_watertight and skin.is_winding_consistent
        assert skin.body_count == new.fragment_count == 2 ** (axis + 1)
        labels = new.skin_labels.numpy()
        assert len(labels) == len(points)
        assert np.all(labels[faces] == labels[faces[:, :1]])
        for label in range(new.fragment_count):
            for i, cut in enumerate((0.113, 0.071)[: axis + 1]):
                signs = np.sign(points[labels == label, i] - cut)
                assert np.all(
                    signs
                    == np.sign(
                        new.x.numpy()[new.labels.numpy() == label, i].mean() - cut
                    )
                )
        system.step()
        if bundle:
            system.download()
        new.check()
    if bundle:
        assert top.cut([0.081, 0.038, 0.043], [1, 0, 0], material="rod")
        system.step()
        system.download()
        assert world().model.mpm.fragment_count == 4


@pytest.mark.parametrize("mode", ["energy", "tension", "tet"])
def test_mixed_bundle_failure(mode):
    r = _mixed_bundle(shell=mode != "tet")
    top = Topology(r)
    w = r.simulation.world
    graph = r.graph
    with pytest.raises(ValueError, match="Topology"):
        Topology(r.simulation).cut([0.26, 0, 0], [1, 0, 0], material="mpm")
    assert top.cut([1, 1, 1], [1, 0, 0], material="fem") is None
    assert not top.events and graph is r.graph
    q = w.positions()
    q[-4:, 0] += (q[-4:, 0] - 0.24) * 0.1
    w.set_kinematics(q, w.velocities())
    if mode == "tet":
        change = top.fracture(0.05, material="fem")
    elif mode == "tension":
        change = top.tear((0.05, 0.1))
    else:
        change = top.tear(fracture_energy=(1e-6, 1e-6))
    assert change is not None
    assert len(top.events) == 1 and top.events[0].material == "fem"
    np.testing.assert_array_equal(
        r.simulation.world.model.mpm.x.numpy(), w.model.mpm.x.numpy()
    )
    r.step()
    r.download()
    assert r.fit_error < 1e-5


def test_mixed_bundle_rejects_disabled_grid(monkeypatch):
    from pathlib import Path

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "examples"))
    from stflip_suite import mixture

    with pytest.raises(ValueError, match="requires local grid DAT"):
        mixture(0.002, local_dat=False)


@pytest.mark.parametrize("edit", ["rod", "fem", "standalone"])
def test_mixed_bundle_refine_untouched_skin(monkeypatch, edit):
    system, world = _closed_skin_system(monkeypatch, edit != "standalone")
    top = Topology(system)
    assert top.cut([0.113, 0, 0], [1, 0, 0], gap=0.002, material="mpm")
    w = world()
    m = w.model.mpm
    # Stretch a closed, two-field material until the longest edge needs
    # subdivision during a rebuild of another material.
    x = m.x.numpy()
    x[:, 2] = 0.049 + 1.6 * (x[:, 2] - 0.049)
    m.x.copy_(x)
    q = w.positions()
    vel = w.velocities()
    sl = slice(m.nodes, m.fem_offset)
    q[sl, 2] = 0.049 + 1.6 * (q[sl, 2] - 0.049)
    vel[sl] = q[sl] * 0.2
    w.set_kinematics(q, vel)
    w.set_targets(q)
    f = w.force.numpy()
    f[m.nodes, 2] = 0.0001
    w.set_forces(f)
    if edit == "rod":
        assert top.cut([0.081, 0.038, 0.043], [1, 0, 0], material="rod")
    else:
        assert top.cut([0, 0, 0.05], [0, 0, 1], material="fem")
    nw = world()
    n = nw.model.mpm
    assert n.surface > m.surface
    labels = n.skin_labels.numpy()
    assert len(labels) == n.surface
    np.testing.assert_array_equal(labels[: m.surface], m.skin_labels.numpy())
    faces = nw.model.surface_triangles.numpy()
    faces = faces[faces[:, 0] < n.fem_offset] - n.nodes
    assert np.all(labels[faces] == labels[faces[:, :1]])
    ns = slice(n.nodes, n.fem_offset)
    pos = nw.positions()[ns]
    np.testing.assert_array_equal(pos[: m.surface], q[sl])
    np.testing.assert_allclose(nw.velocities()[ns], pos * 0.2, atol=1e-8)
    np.testing.assert_allclose(nw.target.numpy()[ns], pos, atol=1e-8)
    np.testing.assert_array_equal(nw.force.numpy()[ns].sum(0), f[sl].sum(0))
    system.step()
    if edit != "standalone":
        system.download()
    n.check()


@pytest.mark.parametrize("bundle", [True, False])
def test_mixed_bundle_skin_force_on_lip(monkeypatch, bundle):
    system, world = _closed_skin_system(monkeypatch, bundle)
    w = world()
    m = w.model.mpm
    q = m.embedding_state.positions.numpy()
    hit = np.flatnonzero(abs(q[:, 0] - 0.115) < 1.0e-7)[0]
    load = w.force.numpy()
    load[m.nodes + hit] = [0.0, 0.0002, 0.0001]
    w.set_forces(load)
    assert Topology(system).cut([0.115, 0, 0], [1, 0, 0], material="mpm", gap=0.002)
    nw = world()
    n = nw.model.mpm
    force = nw.force.numpy()[n.nodes : n.fem_offset]
    ids = np.flatnonzero(np.any(force != 0, axis=1))
    assert len(ids) == 2 and len(np.unique(n.skin_labels.numpy()[ids])) == 2
    np.testing.assert_allclose(
        force[ids], np.repeat(load[[m.nodes + hit]], 2, axis=0) / 2
    )
    np.testing.assert_allclose(
        n.embedding_state.positions.numpy()[ids].mean(0), q[hit], atol=1.0e-7
    )
    system.step()
    if bundle:
        system.download()
    n.check()
