import numpy as np
import pytest
from enjade import Topology, CosseratMaterial, Simulation, Model, SimulationCfg
from enjade.model.particles import MPMAlgo, MPMSettings, MPMClay
from enjade.solver.rod import CudaRod


@pytest.mark.parametrize("x", [0.105, 0.1])
def test_rod_event(x):
    r = CosseratMaterial().create_rod(
        np.linspace([0, 0, 0.2], [0.2, 0, 0.2], 21), pinned=[0]
    )
    s = CudaRod(r, 0.002, contact=True)
    f = np.zeros_like(r.x)
    f[10] = [0.01, 0, 0]
    s.set_load(forces=f, torques=f * 0.01, gravity=0)
    mass = s.mass.sum()
    t = Topology(s)
    assert t.cut([1, 0, 0], [1, 0, 0]) is None
    t.cut([x, 0, 0], [1, 0, 0], gap=0.0018)
    assert s.rods[0].pinned[0] and not s.rods[1].pinned[0]
    assert len(t.events) == 1 and t.events[0].after == 2
    np.testing.assert_allclose(s.forces.sum(0), f.sum(0))
    np.testing.assert_allclose(s.torques.sum(0), f.sum(0) * 0.01)
    assert s.mass.sum() == pytest.approx(mass)
    s.step()
    s.download()
    assert np.isfinite(s.fit_error)


def test_reserved_fields_replay(monkeypatch):
    q = (np.indices((8, 6, 4)).reshape(3, -1).T - [3.5, 2.5, 1.5]) * 0.008 + 0.25
    v = np.sign(q - 0.25) * 0.1
    cfg = MPMSettings(
        nodes=33,
        spacing=0.016,
        dt=0.002,
        gravity=(0, 0, 0),
        field_capacity=4,
        active_node_capacity=2048,
    )
    m = MPMAlgo(q, 0.008**3, v, material=MPMClay(work_hardening=0.1), settings=cfg)
    sim = Simulation(
        Model.mesh([], mpm=m),
        cfg=SimulationCfg(dt=cfg.dt, gravity=cfg.gravity, sweeps=cfg.sweeps),
    )
    sim.enable_graph()
    graph = sim.graph
    t = Topology(sim)
    labels = m.labels
    original = labels.numpy()

    def reject(sim, index, change, **kwargs):
        assert change.count == 2
        assert len(np.unique(change.labels.numpy())) == 2
        raise ValueError("rejected fields")

    with monkeypatch.context() as patch:
        patch.setattr("enjade.model.topology.commit", reject)
        with pytest.raises(ValueError, match="rejected fields"):
            t.cut([0.25] * 3, [1, 0, 0])
    assert not t.events and m.fragment_count == 1
    np.testing.assert_array_equal(labels.numpy(), original)
    for direction in np.eye(3)[:2]:
        assert t.cut([0.25] * 3, direction)
        assert not t.cut([0.25] * 3, direction)
        assert sim.graph is graph
        sim.step()
        m.check()
    assert m.labels is labels
    assert t.events[-1].after == 4
    assert np.mean(np.sign(v[:, 0]) * m.v.numpy()[:, 0]) > 0.09
    sim.reset([0])
    assert len(np.unique(m.labels.numpy())) == 4
    sim.step()
    m.check()


def test_angular_momentum():
    q = np.vstack((np.zeros(3), np.eye(3) * 0.1))
    v = np.cross([1, -2, 3], q) + [0.7, 0.2, 0.1]
    s = Simulation(Model.mesh(q, tets=[[0, 1, 2, 3]], mass=[0.3, 0.1, 0.1, 0.2]))
    s.worlds[0].set_kinematics(q, v)

    def totals():
        w = s.worlds[0]
        mass = w.model.data.particle_mass.numpy()
        mom = mass[:, None] * w.velocities()
        return np.r_[mass.sum(), mom.sum(0), np.cross(w.positions(), mom).sum(0)]

    before = totals()
    Topology(s).cut([0.04, 0, 0], [1, 0, 0], gap=0.003)
    np.testing.assert_allclose(totals(), before, atol=2e-7)


@pytest.mark.parametrize("reserved", [False, True])
@pytest.mark.parametrize("loaded", [False, True])
@pytest.mark.parametrize("coordinates", ["auto", "unit"])
def test_fields_mixed_impact(reserved, loaded, coordinates):
    from enjade import SolverSettings

    q = np.array(
        [[0.12, 0.12, 0.2], [0.48, 0.12, 0.2], [0.3, 0.48, 0.2], [0.3, 0.3, 0.12]]
    )
    model = Model.mesh(
        q, tets=[[0, 2, 1, 3]], solid=(1e4, 0.3, 0), mass=0.01, planes=[[0, 0, 1, 0]]
    )
    cfg = MPMSettings(
        nodes=17,
        spacing=0.04,
        boundary=1,
        dt=0.002,
        gravity=(0, 0, 0),
        field_capacity=2 if reserved else 1,
        active_node_capacity=512,
    )
    x = np.array([[0.287, 0.24, 0.219], [0.313, 0.24, 0.219]])
    m = MPMAlgo(x, 0.01**3, [[0, 0, -3], [0, 0, -3]], settings=cfg, material=MPMClay())
    model.add_mpm(m)
    solver = SolverSettings(hybrid_dat_coordinates=coordinates)
    s = Simulation(
        model, cfg=SimulationCfg(dt=cfg.dt, gravity=cfg.gravity, solver=solver)
    )
    s.enable_graph()
    graph = s.graph
    top = Topology(s)
    if loaded:
        for _ in range(3):
            s.step()
        history = s.worlds[0].contact_snapshot(forces_only=True)
        assert np.linalg.norm(history["lam"]) > 0
    assert top.cut([0.3, 0, 0], [1, 0, 0], material="mpm")
    assert s.graph is not None and (s.graph is graph) == reserved
    assert top.events[0].after == 2
    m = s.worlds[0].model.mpm
    assert m.fields == 2
    if coordinates == "unit":
        assert s.dat_report()["lp_columns"] == m.nodes + m.fem_count
    if loaded:
        restored = s.worlds[0].contact_snapshot(forces_only=True)
        for key in ("keys", "ids", "weights", "normals", "lam", "stiffness"):
            np.testing.assert_array_equal(history[key], restored[key])
    for step in range(12):
        s.step()
        m.check()
        if loaded and not step:
            # Every retained corner must point into a live incidence row in
            # the new assembly, including when no features were born or lost.
            assembly = s._solvers[0].assembly
            h = s.worlds[0].contact_history
            slots = h.previous.numpy()[: h.control.numpy()[1]]
            assert len(slots)
            local, corner = np.where(h.ids.numpy()[:, slots].T >= 0)
            codes = slots[local] * 4 + corner
            vertices = h.ids.numpy()[corner, slots[local]]
            at = h.order_rank.numpy()[codes]
            begin = assembly.local.contact_offsets.numpy()[0, vertices]
            end = assembly.data.contact_ends.numpy()[0, vertices]
            assert np.all((begin <= at) & (at < end))
            np.testing.assert_array_equal(
                assembly.data.contact_sources.numpy()[0, at], codes
            )
        p = s.worlds[0].positions()[m.fem_offset :]
        n = np.cross(p[1] - p[0], p[2] - p[0])
        assert np.min((m.x.numpy() - p[0]) @ n / np.linalg.norm(n)) >= 0.005 - 1e-6
    assert p[:, 2].mean() < q[:, 2].mean() - 1e-5


def test_sorted_stencils():
    from enjade.model.particles import MPMSnow

    rng = np.random.default_rng(712)
    x = rng.uniform(0.2, 0.32, (1207, 3))
    v = (x - 0.26) * [-1.25, 0.2, 0.41]

    def solve(sort):
        cfg = MPMSettings(
            nodes=33,
            spacing=0.016,
            boundary=1,
            dt=0.002,
            gravity=(0, 0, 0),
            sorted_transfer=sort,
            active_node_capacity=2700,
        )
        m = MPMAlgo(x, 0.008**3, v, settings=cfg, material=MPMSnow(hardening=5.0))
        s = Simulation(
            Model.mesh([], mpm=m), cfg=SimulationCfg(dt=cfg.dt, gravity=cfg.gravity)
        )
        s.enable_graph()
        for _ in range(14):
            s.step()
        m.check()
        return m.x.numpy(), m.F.numpy(), m.plastic_volume.numpy()

    direct = solve(False)
    sorted_result = solve(True)
    for a, b, tol in zip(direct, sorted_result, [2e-5, 6e-4, 6e-4]):
        np.testing.assert_allclose(a, b, atol=tol)


def test_rod_plane_transfer():
    q = np.linspace([0, 0, 0.04], [0.2, 0, 0.04], 21)
    r = CosseratMaterial().create_rod(q)
    s = CudaRod(r, 0.002, ground=True)
    for _ in range(62):
        s.step()
    s.download()
    ph = s.simulation.worlds[0].plane_history
    saved = ph.state.numpy()
    assert np.any(saved)
    s.cut(8, gap=0.0018)
    state = s.simulation.worlds[0].plane_history.state.numpy()
    np.testing.assert_array_equal(state[:, : 9 * s.k], saved[:, : 9 * s.k])
    np.testing.assert_array_equal(state[:, 11 * s.k :], saved[:, 9 * s.k :])
    s.step()
    s.download()


@pytest.mark.parametrize("shuffle", [False, True])
def test_mixed_cell_impulses(shuffle):
    # Include a mixed cell, neighbouring cells, two same-field points,
    # and a fast pair separated by more than two cells.
    x = np.array([0.202, 0.206, 0.210, 0.238, 0.242, 0.282, 0.286, 0.32, 0.402])
    labels = np.array([0, 1, 0, 1, 2, 2, 2, 3, 4])
    speed = np.array([3, 0, -3, 1.5, -1.5, 1, -1.0, 21, -21])
    if shuffle:
        order = np.random.default_rng(23).permutation(len(x))
        x, labels, speed = x[order], labels[order], speed[order]
    cfg = MPMSettings(
        nodes=13,
        spacing=0.04,
        dt=0.002,
        boundary=1,
        gravity=(0, 0, 0),
        active_node_capacity=256,
    )
    q = np.column_stack((x, np.full((len(x), 2), 0.23)))
    v = np.zeros_like(q)
    v[:, 0] = speed
    dp = 0.003
    m = MPMAlgo(q, dp**3, v, material=MPMClay(), settings=cfg, fragments=labels)
    sim = Simulation(
        Model.mesh([], mpm=m), cfg=SimulationCfg(dt=cfg.dt, gravity=cfg.gravity)
    )
    a = sim._solvers[0].assembly
    transfer = a.transfer_in[2].__self__
    for stage in a.transfer_in:
        stage()
    m.check()
    # Exhaustive equal-mass impulse oracle independent of grid occupancy.
    dx = x[:, None] - x
    closing = -(speed[:, None] - speed) * np.sign(dx)
    closing -= np.maximum(np.abs(dx) - dp, 0) / cfg.dt
    active = (closing > 0) & (labels[:, None] != labels)
    count = active.sum(1)
    weight = np.maximum(count[:, None], count).clip(min=1)
    dv = np.where(active, 0.5 * np.sign(dx) * closing / weight, 0).sum(1)
    assert np.count_nonzero(active) == 8
    np.testing.assert_array_equal(transfer.contact[3].numpy(), count)
    np.testing.assert_allclose(
        transfer.contact[-1].numpy()[:, 0], speed + dv, atol=1e-5
    )


@pytest.mark.parametrize("reverse", [False, True])
def test_field_box_exhaustive(reverse):
    # Large independent nodal motions may cancel at a particle. Check the
    # swept row caps against every pair, without using a spatial index.
    cfg = MPMSettings(
        nodes=13,
        spacing=0.04,
        dt=0.002,
        boundary=1,
        gravity=(0, 0, 0),
        active_node_capacity=1024,
    )
    rng = np.random.default_rng(890)
    q = rng.uniform(0.16, 0.32, (24, 3))
    q[:2] = [[0.199, 0.23, 0.224], [0.281, 0.23, 0.224]]
    labels = np.arange(len(q)) % 4
    diam = np.full(len(q), 0.003)
    if reverse:
        labels = 3 - labels
        diam = rng.uniform(0.002, 0.005, len(q))
        from dataclasses import replace

        cfg = replace(cfg, field_capacity=8)
    m = MPMAlgo(q, diam**3, material=MPMClay(), settings=cfg, fragments=labels)
    sim = Simulation(
        Model.mesh([], mpm=m, planes=[[0, 0, 1, 0]]),
        cfg=SimulationCfg(dt=cfg.dt, gravity=cfg.gravity),
    )
    sim.step()  # Publish the support plane before replaying just the limiter.
    s = sim._solvers[0]
    for stage in s.assembly.transfer_in:
        stage()
    limits = s.grid_limits
    g = s.integration
    xyz = g.positions.numpy()[0, m.nodes : m.fem_offset, :3].astype(float)
    np.testing.assert_allclose(xyz, q, atol=1e-7)
    mapped = s.assembly.grid.mapped.numpy()
    w = m.embedding_state.weights.numpy()
    assert np.min(mapped) >= 0
    for trial in range(4):
        step = np.zeros(g.displacement.shape, np.float32)
        step[0, : m.nodes, :2] = rng.uniform(-0.025, 0.025, (m.nodes, 2))
        step[0, mapped[0], 0] = 0.061
        step[0, mapped[1], 0] = -0.029
        if trial == 1:
            step[0, mapped[0, 1], 0] = -0.061 / w[0, 1]
            step[0, mapped[0, 0], 0] = 0.061 / w[0, 0]
        alpha = np.ones(m.nodes)
        for i, j in zip(*np.triu_indices(len(q), 1), strict=True):
            if labels[i] == labels[j]:
                continue
            d = xyz[j] - xyz[i]
            dist = np.linalg.norm(d)
            ids = mapped[[i, j]]
            closing = (
                (step[0, ids, :3] @ (d / dist)) * w[[i, j]] * np.array([[1], [-1]])
            )
            cl = closing.clip(min=0).sum()
            gap = dist - 0.5 * (diam[i] + diam[j])
            if cl > gap and cl > 0:
                frac = gap / cl
                bound = max(0, min(frac * limits.args.gamma, frac - 1e-3))
                np.minimum.at(alpha, ids[closing > 0], bound)
        assert alpha.min() < 1
        g.displacement.copy_(step)
        limits.preclip()
        actual = g.displacement.numpy()[0, : m.nodes, :3]
        np.testing.assert_allclose(
            actual, step[0, : m.nodes, :3] * alpha[:, None], atol=1e-7
        )


@pytest.mark.parametrize("speed", [0.0, -0.1, 0.18])
@pytest.mark.parametrize("dt", [0.001, 0.004])
def test_recover_fragment_overlap(speed, dt):
    # Compressed material may begin a zero-opening cut with overlapping
    # collision radii. Hold the pose and check the first impulse separately.
    dp = 0.008
    penetration = 0.0003
    q = np.full((2, 3), 0.22)
    q[:, 0] += np.array([-0.5, 0.5]) * (dp - penetration)
    v = np.zeros_like(q)
    v[:, 0] = [-0.5 * speed, 0.5 * speed]
    cfg = MPMSettings(
        nodes=13,
        spacing=0.04,
        dt=dt,
        boundary=1,
        gravity=(0, 0, 0),
        field_capacity=2,
        active_node_capacity=256,
    )
    m = MPMAlgo(q, dp**3, v, material=MPMClay(), settings=cfg)
    sim = Simulation(
        Model.mesh([], mpm=m), cfg=SimulationCfg(dt=dt, gravity=cfg.gravity)
    )
    sim.enable_graph()
    start = m.x.numpy()
    assert Topology(sim).cut([0.22] * 3, [1, 0, 0], gap=0)
    np.testing.assert_array_equal(m.x.numpy(), start)
    sim.step()
    m.check()
    dx = m.x.numpy()[1] - m.x.numpy()[0]
    mass = m.mass.numpy()
    # Backward Euler normal relaxation from rest after inelastic arrest.
    stiffness = m.material.young * np.pi * (0.5 * dp) ** 2 / dp
    tau = np.sqrt(mass[0] * 0.5 / stiffness)
    target = penetration * dt / (dt + tau) ** 2
    np.testing.assert_allclose(m.v.numpy().sum(0), 0, atol=5e-5)
    np.testing.assert_allclose(
        dx[0], dp - penetration + dt * max(target, speed), atol=3e-7
    )
    assert 0.5 * np.sum(mass[:, None] * m.v.numpy() ** 2) <= (
        0.5 * np.sum(mass[:, None] * v**2) + 0.5 * stiffness * penetration**2
    )
    for _ in range(8):
        sim.step()
    assert np.linalg.norm(np.diff(m.x.numpy(), axis=0)) >= dp - 1e-6


def test_field_impulse_and_gap():
    from scipy.spatial import cKDTree

    dp = 0.0075
    x = (np.indices((12, 5, 6)).reshape(3, -1).T - [5.5, 2, 2.5]) * dp + 0.30
    side = np.sign(x[:, 0] - 0.30)
    x[:, 0] += side * 0.008
    v = np.zeros_like(x)
    v[:, 0] = -0.18 * side
    cfg = MPMSettings(
        nodes=41,
        spacing=0.015,
        dt=0.002,
        gravity=(0, 0, 0),
        field_capacity=2,
        active_node_capacity=2048,
    )
    m = MPMAlgo(x, dp**3, v, material=MPMClay(), settings=cfg)
    sim = Simulation(
        Model.mesh([], mpm=m), cfg=SimulationCfg(dt=cfg.dt, gravity=cfg.gravity)
    )
    sim.enable_graph()
    Topology(sim).cut([0.30] * 3, [1, 0, 0])
    gaps = []
    for _ in range(55):
        sim.step()
        m.check()
        q = m.x.numpy()
        gaps.append(cKDTree(q[side > 0]).query(q[side < 0])[0].min() - dp)
        assert np.linalg.norm(m.v.numpy().mean(0)) < 0.0005
    assert -1e-6 < min(gaps) < 2e-6
    assert gaps[-1] > min(gaps)


def test_shell_cohesive_energy():
    from enjade import BondedSheets, CohesiveLaw, FiberMaterial

    liner = FiberMaterial(thickness=0.0003, density=650, young=2e6)
    law = CohesiveLaw(stiffness=1e5, strength=200, toughness=0.75)
    q = np.array([[0, 0, 0], [0.05, 0, 0], [0, 0.05, 0]])
    layer = BondedSheets(liner, q, [[0, 1, 2]], direction=[1, 0, 0], gap=0.002, law=law)
    y = layer.model.rest.numpy().astype(float)
    y[3:] += [0.001, 0, 0.0007]
    f, _ = layer.response(y)
    np.testing.assert_allclose(f.sum(0), 0, atol=1e-12)
    np.testing.assert_allclose(np.cross(y, f).sum(0), 0, atol=1e-12)
    s = np.linspace(0, 0.009, 1000)
    work = np.trapezoid(law.stiffness * s * (1 - law.damage(s)), s)
    assert work == pytest.approx(law.toughness, rel=2e-5)
    sim = Simulation(layer.model, cfg=SimulationCfg(gravity=(0, 0, 0), dt=0.0002))
    sim.enable_graph()
    y[3:, 2] += 0.009
    sim.worlds[0].set_kinematics(y, np.zeros_like(y))
    layer.step(sim)
    assert np.allclose(law.damage(layer.peak), 1)
    np.testing.assert_allclose(
        layer.response(layer.model.rest.numpy())[0], 0, atol=1e-9
    )
    layer.reset(sim)
    assert not layer.peak.any()


def test_ductile_cut_inherits_strain():
    from enjade import Plasticity

    q = np.vstack([np.zeros(3), 0.1 * np.eye(3)])
    model = Model.mesh(
        q,
        tets=[[0, 1, 2, 3]],
        pinned=range(4),
        solid=(1e5, 0.3, 0),
        plasticity=Plasticity(yield_stress=1000, hardening=3000),
    )
    sim = Simulation(model, cfg=SimulationCfg(gravity=(0, 0, 0)))
    top = Topology(sim)
    assert top.fracture(plastic_limit=0.02) is None
    sim.worlds[0].set_targets(q * [1.2, 1, 1])
    sim.step()
    history = sim.worlds[0].reference_snapshot()["equivalent_plastic_strain"]
    assert history[0] > 0.02
    change = top.fracture(plastic_limit=0.02)
    np.testing.assert_allclose(
        sim.worlds[0].reference_snapshot()["equivalent_plastic_strain"],
        history[change.parents],
    )


@pytest.mark.parametrize("size", [16, 23, 32])
def test_rod_precision(size):
    rng = np.random.default_rng(1085)
    q = np.linspace([0.0, 0.0, 0.1], [0.15, 0.0, 0.1], size)
    f = rng.normal(size=(3 * size, 3)) * 0.003
    torque = rng.normal(size=f.shape) * 0.00008
    states = []
    for mixed in (False, True):
        rods = [
            CosseratMaterial().create_rod(q + [0, 0.04 * i, 0], pinned=[0])
            for i in range(3)
        ]
        system = CudaRod(rods, 0.002, iterations=8, mixed_precision=mixed)
        system.set_load(forces=f, torques=torque)
        for _ in range(25):
            system.step()
        system.download()
        states.append(system.nodes.numpy())
    np.testing.assert_allclose(*states, atol=2e-6, rtol=2e-5)


def test_rod_cut_mixed(monkeypatch):
    from pathlib import Path

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "examples"))
    from stflip_suite import mixture

    sys = mixture(0.004, True)
    sys.step()
    sys.download()
    w = sys.simulation.worlds[0]
    particles = w.model.mpm.x.numpy()
    fem = w.positions()[-4:]
    left, right = sys.cut(3)
    assert np.linalg.norm(left.x[-1] - right.x[0]) > 0
    new = sys.simulation.worlds[0]
    np.testing.assert_array_equal(new.positions()[-4:], fem)
    np.testing.assert_array_equal(new.model.mpm.x.numpy(), particles)
    sys.step()
    sys.download()
    assert np.isfinite(sys.fit_error)


def test_cut_plane_clearance():
    q = np.vstack([np.zeros(3), 0.1 * np.eye(3)]) + 0.021
    model = Model.mesh(
        q,
        tets=[[0, 1, 2, 3]],
        solid=(1e5, 0.3, 0),
        collision_thickness=0.001,
        planes=[[0, 0, 1, 0.02], [1, 0, 0, 0.02]],
    )
    sim = Simulation(model, cfg=SimulationCfg(gravity=(0, 0, 0)))
    result = Topology(sim).cut([0.04, 0.04, 0.04], [1, 0, 1], gap=0.004)
    assert result is not None
    w = sim.worlds[0]
    x = w.positions()
    assert x[:, [0, 2]].min() >= 0.021 - 1e-8
    y = x[w.model.data.tet_indices.numpy()]
    F = (y[:, 1:] - y[:, :1]).transpose(0, 2, 1) @ w.reference_snapshot()["tet_poses"]
    np.testing.assert_allclose(F, np.broadcast_to(np.eye(3), F.shape), atol=1e-6)
    sim.step()


def test_impossible_cut_atomic():
    q = np.vstack([np.zeros(3), 0.1 * np.eye(3)])
    model = Model.mesh(
        q,
        tets=[[0, 1, 2, 3]],
        solid=(1e5, 0.3, 0),
        planes=[[0, 0, 1, 0], [0, 0, -1, -0.1]],
    )
    sim = Simulation(model, cfg=SimulationCfg(gravity=(0, 0, 0)))
    top = Topology(sim)
    with pytest.raises(ValueError, match="Insufficient clearance"):
        top.cut([0, 0, 0.04], [0, 0, 1], gap=0.004)
    assert not top.events
    np.testing.assert_allclose(sim.worlds[0].positions(), q)


@pytest.mark.parametrize(
    "joint,mpm", [(False, False), (True, False), (False, True), (True, True)]
)
def test_rigid_cut(joint, mpm):
    from mpm_scenes import kinematic_box
    from enjade.model.joints import JointModel

    q = np.vstack([np.zeros(3), 0.1 * np.eye(3)]) + 0.10
    body = kinematic_box([0.02] * 3, [0.25, 0.25, 0.25], "blade")
    bodies = [body]
    joints = []
    if joint:
        base = kinematic_box([0.02] * 3, [0.25, 0.25, 0.35], "base")
        base.mode = "static"
        body.mode = "dynamic"
        bodies = [base, body]
        joints = [
            JointModel(
                0,
                1,
                "prismatic",
                parent_position=[0.0, 0.0, -0.1],
                stiffness=1e6,
                kp=950,
                kd=48,
                name="z",
            )
        ]
    model = Model.mesh(
        q, tets=[[0, 1, 2, 3]], solid=(1e5, 0.3, 0), planes=[[0, 0, 1, 0]]
    ).with_bodies(bodies, joints=joints)
    if mpm:
        cfg = MPMSettings(
            nodes=17,
            spacing=0.04,
            boundary=1,
            dt=0.002,
            gravity=(0, 0, 0),
            field_capacity=1 if joint else 2,
            active_node_capacity=512,
        )
        x = np.array([[0.30, 0.23, 0.35], [0.33, 0.23, 0.35]])
        m = MPMAlgo(x, 0.01**3, settings=cfg, material=MPMClay())
        model.add_mpm(m)
    sim = Simulation(model, cfg=SimulationCfg(dt=0.002, gravity=(0, 0, 0)))
    sim.enable_graph()
    w = sim.worlds[0]
    if mpm and not joint:
        assert Topology(sim).cut([0.315, 0, 0], [1, 0, 0], material="mpm")
    if joint:
        w.set_joint_control("z", target=-0.012)
    else:
        w.set_body_target("blade", [0.25, 0.25, 0.24], [1, 0, 0, 0])
    for _ in range(4):
        sim.step()
    state = w.body_snapshot()
    pos = w.positions()[-8:]
    if joint:
        js = w.joint_snapshot()
    if joint and mpm:
        assert Topology(sim).cut([0.315, 0, 0], [1, 0, 0], material="mpm")
        w = sim.worlds[0]
        m = w.model.mpm
        np.testing.assert_array_equal(w.positions()[-8:], pos)
        for k in ("control", "state", "multiplier"):
            np.testing.assert_array_equal(w.joint_snapshot()[k], js[k])
    event = Topology(sim).cut([0.14, 0, 0], [1, 0, 0])
    assert event is not None
    w = sim.worlds[0]
    if mpm:
        assert w.model.mpm.fragment_count == 2
        np.testing.assert_array_equal(w.model.mpm.labels.numpy(), m.labels.numpy())
        np.testing.assert_array_equal(w.model.mpm.x.numpy(), m.x.numpy())
    np.testing.assert_array_equal(w.positions()[-8:], pos)
    for k, v in state.items():
        np.testing.assert_array_equal(w.body_snapshot()[k], v)
    if joint:
        for k in ("control", "state", "multiplier"):
            np.testing.assert_array_equal(w.joint_snapshot()[k], js[k])
    sim.step()
    assert w.body_pose_by_name("blade")[2] < 0.25


def test_rod_cut_plastic_shell():
    from enjade import Plasticity, FiberMaterial

    q = np.array(
        [[0.0, 0.0, 0.0], [0.05, 0.0, 0.0], [0.0, 0.05, 0.0], [0.05, 0.05, 0.0]]
    )
    mesh = FiberMaterial().create_model(
        q,
        [[0, 1, 2], [1, 3, 2]],
        direction=[1, 0, 0],
        pinned_vertices=range(4),
        plasticity=Plasticity(
            fiber_yield=(0.01, 0.01), yield_angle=0.01, crease_softening=1.5, rate=100
        ),
    )
    rod = CosseratMaterial().create_rod(np.linspace([0, 0, 0.1], [0.15, 0, 0.1], 12))
    system = CudaRod(rod, 0.002, mesh=mesh)
    w = system.simulation.worlds[0]
    target = w.positions()
    target[-4:] *= [1.12, 1, 1]
    target[-1, 2] = 0.012
    w.set_targets(target)
    initial = w.reference_snapshot()
    for _ in range(4):
        system.step()
    system.download()
    saved = w.reference_snapshot()
    assert np.any(saved["tri_poses"][-2:] != initial["tri_poses"][-2:])
    system.cut(5)
    updated = system.simulation.worlds[0].reference_snapshot()
    for field in ("tri_poses", "edge_rest_angle", "edge_bending_properties"):
        n = len(getattr(mesh.data, field))
        np.testing.assert_array_equal(updated[field][-n:], saved[field][-n:])
    system.step()
    system.download()
    system.reset()
    reset = system.simulation.world.reference_snapshot()
    for field in ("tri_poses", "edge_rest_angle", "edge_bending_properties"):
        n = len(getattr(mesh.data, field))
        np.testing.assert_array_equal(reset[field][-n:], saved[field][-n:])


def test_grow_mixed_fields_preserves_history():
    from enjade import Plasticity

    # With no explicit grid cap each split changes the physical index
    # of every particle and every material vertex in the coupled solver.
    cfg = MPMSettings(
        nodes=9, spacing=0.1, dt=0.002, boundary=1, gravity=(0, 0, 0)
    )
    x = (np.indices((4, 4, 2)).reshape(3, -1).T - [1.5, 1.5, 0.5]) * 0.012 + 0.50
    m = MPMAlgo(x, 0.012**3, settings=cfg, material=MPMClay())
    q = np.vstack([np.zeros(3), 0.1 * np.eye(3)]) + 0.2
    model = Model.mesh(
        q,
        tets=[[0, 1, 2, 3]],
        pinned=range(4),
        solid=(1e5, 0.3, 0),
        plasticity=Plasticity(yield_stress=1000, hardening=3000),
        planes=[[0, 0, 1, 0.19]],
        mpm=m,
    )
    sim = Simulation(model, cfg=SimulationCfg(dt=cfg.dt, gravity=cfg.gravity))
    sim.enable_graph()
    world = sim.worlds[0]
    targets = world.positions()
    targets[-3, 0] += 0.02
    world.set_targets(targets)
    force = np.zeros_like(targets)
    force[-2, 0] = 0.1
    world.set_forces(force)
    sim.step()
    top = Topology(sim)
    for normal, count in zip(np.eye(3)[:2], (2, 4), strict=True):
        reference = world.reference_snapshot()
        assert reference["equivalent_plastic_strain"][0] > 0
        m = world.model.mpm
        old = {
            name: getattr(world, name).numpy()[m.nodes :]
            for name in ("position_data", "velocity", "target", "force")
        }
        assert top.cut([0.5] * 3, normal, material="mpm")
        world = sim.worlds[0]
        assert world.model.mpm.fields == count
        assert m.nodes < world.model.mpm.nodes == min(count * cfg.nodes**3, 64 * len(x))
        for key, value in reference.items():
            np.testing.assert_array_equal(world.reference_snapshot()[key], value)
        for key, value in old.items():
            np.testing.assert_array_equal(
                getattr(world, key).numpy()[world.model.mpm.nodes :], value
            )
        for key in ("x", "v", "F", "G", "accumulated", "plastic_volume"):
            np.testing.assert_array_equal(
                getattr(world.model.mpm, key).numpy(), getattr(m, key).numpy()
            )
        assert not top.cut([0.5] * 3, normal, material="mpm")
        sim.step()
        world.model.mpm.check()
    assert [(ev.before, ev.after) for ev in top.events] == [(1, 2), (2, 4)]


@pytest.mark.parametrize("reserve", [1, 4])
def test_mixed_open_recut(reserve):
    from mpm_scenes import kinematic_box
    from enjade import SolverSettings

    x = (np.indices((4, 4, 2)).reshape(3, -1).T - [1.5, 1.5, 0.5]) * 0.012 + 0.5
    cfg = MPMSettings(
        nodes=9,
        spacing=0.1,
        dt=0.002,
        gravity=(0, 0, 0),
        boundary=1,
        field_capacity=reserve,
    )
    m = MPMAlgo(x, 0.012**3, settings=cfg, material=MPMClay())
    plate = kinematic_box([0.12, 0.12, 0.002], [0.5, 0.5, 0.55], "plate")
    q = np.vstack([np.zeros(3), 0.1 * np.eye(3)]) + 0.2
    model = Model.mesh(
        q,
        tets=[[0, 1, 2, 3]],
        pinned=range(4),
        solid=(1e5, 0.3, 0),
        bodies=[plate],
        planes=[[0, 0, 1, 0.19]],
        mpm=m,
    )
    sim = Simulation(
        model,
        cfg=SimulationCfg(
            dt=cfg.dt,
            gravity=cfg.gravity,
            solver=SolverSettings(hybrid_dat_coordinates="unit"),
        ),
    )
    sim.enable_graph()
    sim.worlds[0].set_body_target("plate", [0.5, 0.5, 0.54], [1, 0, 0, 0])
    sim.step()
    top = Topology(sim)
    for j in (0, 1):
        world = sim.worlds[0]
        m = world.model.mpm
        before = world.positions()[m.fem_offset :]
        x = m.x.numpy()
        body = world.body_snapshot()
        e = top.cut([0.5] * 3, np.eye(3)[j], gap=0.006, material="mpm")
        assert e.opening == 0.006
        w = sim.worlds[0]
        after = w.model.mpm
        assert after.fragment_count == 2 ** (j + 1)
        np.testing.assert_array_equal(before, w.positions()[after.fem_offset :])
        for key in body:
            np.testing.assert_array_equal(body[key], w.body_snapshot()[key])
        from solver_helpers import assert_affine_transfer

        assert_affine_transfer(m, after)
        for key in ("v", "mass", "F", "accumulated", "plastic_volume"):
            np.testing.assert_array_equal(
                getattr(m, key).numpy(), getattr(after, key).numpy()
            )
        expected = x + e.side[:, None] * np.eye(3)[j] * 0.003
        np.testing.assert_allclose(after.x.numpy(), expected, atol=1e-7)
        np.testing.assert_array_equal(
            w.positions()[after.nodes : after.fem_offset], after.x.numpy()
        )
        assert sim.graph is not None
        sim.step()
        after.check()
    sim.reset([0])
    np.testing.assert_allclose(after.x.numpy(), expected, atol=1e-7)


@pytest.mark.parametrize("points", [2, 16])
def test_open_thin_wall_rejected(points):
    from mpm_scenes import kinematic_box

    cfg = MPMSettings(
        nodes=12,
        spacing=0.06,
        dt=0.002,
        gravity=(0, 0, 0),
        boundary=1,
        field_capacity=2,
    )
    m = MPMAlgo(
        [
            [x, y, 0.3]
            for x in (0.26, 0.34)
            for y in np.linspace(0.27, 0.33, points // 2)
        ],
        0.01**3,
        settings=cfg,
        material=MPMClay(),
    )
    slab = kinematic_box([0.001, 0.16, 0.16], [0.36, 0.3, 0.3], "thin")
    slab.mode = "static"
    sim = Simulation(
        Model.mesh([], mpm=m, bodies=[slab]),
        cfg=SimulationCfg(dt=cfg.dt, gravity=cfg.gravity),
    )
    sim.enable_graph()
    before = m.x.numpy()
    graph = sim.graph
    t = Topology(sim)
    # The final centre at .38 clears the 1 mm wall but the sweep crosses it.
    with pytest.raises(ValueError, match="clearance"):
        t.cut([0.30] * 3, [1, 0, 0], material="mpm", gap=0.08)
    assert not t.events and sim.graph is graph and m.fragment_count == 1
    np.testing.assert_array_equal(m.x.numpy(), before)
    np.testing.assert_array_equal(m.labels.numpy(), 0)
    sim.step()
    m.check()


@pytest.mark.parametrize("radius", [-1.0, 0.0, 0.0012])
def test_particle_opening_plane_bounds(radius):
    from enjade import ContactSettings

    contact = ContactSettings(plane_radius=radius)
    cfg = MPMSettings(
        nodes=12,
        spacing=0.06,
        dt=0.002,
        gravity=(0, 0, 0),
        boundary=1,
    )
    m = MPMAlgo(
        [[0.30, 0.30, 0.31], [0.30, 0.30, 0.33]],
        0.01**3,
        settings=cfg,
        material=MPMClay(),
    )
    for bounded in (True, False):
        planes = [[0, 0, 1, 0.30]] + ([[0, 0, -1, -0.34]] if bounded else [])
        sim = Simulation(
            Model.mesh([], mpm=m, planes=planes, contact=contact),
            cfg=SimulationCfg(dt=cfg.dt, gravity=cfg.gravity),
        )
        t = Topology(sim)
        if bounded:
            with pytest.raises(ValueError, match="clearance"):
                t.cut([0, 0, 0.32], [0, 0, 1], gap=0.02)
            assert not t.events
            m = MPMAlgo(m.x, m.volume, settings=cfg, material=MPMClay())
        else:
            t.cut([0, 0, 0.32], [0, 0, 1], gap=0.02)
            after = sim.worlds[0].model.mpm
            pad = contact.radius if radius < 0 else radius
            np.testing.assert_allclose(
                after.x.numpy()[:, 2], np.array([0.305, 0.345]) + pad, atol=1e-7
            )
            sim.step()
            after.check()


def test_open_swept_sphere_features():
    from enjade.model.opening import _separated

    tri = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    # Face crossing, edge grazing, clear edge, clear vertex, parallel face.
    a = np.array(
        [
            [0.3, 0.3, -0.4],
            [0.4, -0.09, -0.2],
            [0.4, -0.11, -0.2],
            [-0.08, -0.08, -0.4],
            [0.1, 0.3, 0.12],
        ]
    )
    b = a.copy()
    b[:4, 2] = 0.4
    b[-1, 0] = 0.6
    for t in (tri, tri[::-1]):
        np.testing.assert_array_equal(
            _separated(
                np.broadcast_to(t, (len(a), 2, 3, 3)),
                np.stack((a, b), axis=1)[:, :, None, :],
                np.full(len(a), 0.1),
            ),
            [False, False, True, True, True],
        )


@pytest.mark.parametrize("recover", [False, True])
def test_recover_grid_shared_nodes(recover):
    # Two simultaneous contacts share nodes on both sides. Start with no
    # normal motion and test only the correction before unilateral limits.
    dp = 0.008
    x = np.array([[a, b, 0.217] for a in (0.216, 0.2236) for b in (0.209, 0.219)])
    cfg = MPMSettings(
        nodes=13,
        spacing=0.04,
        dt=0.002,
        boundary=1,
        gravity=(0, 0, 0),
        field_capacity=2,
        active_node_capacity=256,
        recover_overlap=recover,
    )
    m = MPMAlgo(x, dp**3, material=MPMClay(), settings=cfg, fragments=[0, 0, 1, 1])
    sim = Simulation(
        Model.mesh([], mpm=m), cfg=SimulationCfg(dt=cfg.dt, gravity=cfg.gravity)
    )
    s = sim._solvers[0]
    for stage in s.assembly.transfer_in:
        stage()
    g = s.integration
    mapped = s.assembly.grid.mapped.numpy()
    w = m.embedding_state.weights.numpy()
    ids = s.assembly.grid.grid_ids.numpy().reshape(-1)
    active = np.flatnonzero(ids >= 0)
    mass = m.grid_mass.numpy().reshape(-1)[ids[active]]
    step = np.zeros(g.displacement.shape, np.float32)
    step[0, active, 1] = 0.00027
    g.displacement.copy_(step)
    if recover:
        s.grid_limits.recovery.stage(4)
    else:
        assert s.grid_limits.recovery is None
    actual = g.displacement.numpy()[0]
    np.testing.assert_array_equal(actual[:, 1:], step[0, :, 1:])
    np.testing.assert_allclose(mass @ actual[active, 0], 0, atol=1e-13)
    normal = (w * actual[mapped, 0]).sum(axis=1)
    if recover:
        assert (normal[:2] < 0).all() and (normal[2:] > 0).all()
        assert np.all(normal[2:] - normal[:2] < dp - (x[2:, 0] - x[:2, 0]))
    else:
        np.testing.assert_array_equal(normal, 0)


def _disk_world(x, labels, reserve):
    cfg = MPMSettings(
        nodes=17,
        spacing=0.04,
        dt=0.002,
        boundary=1,
        gravity=(0, 0, 0),
        field_capacity=reserve,
        active_node_capacity=512,
    )
    m = MPMAlgo(x, 0.008**3, settings=cfg, material=MPMClay(), fragments=labels)
    model = Model.mesh(
        np.vstack([np.zeros(3), 0.04 * np.eye(3)]) + 0.12,
        tets=[[0, 1, 2, 3]],
        pinned=range(4),
        solid=(1e5, 0.3, 0),
        mpm=m,
    )
    sim = Simulation(model, cfg=SimulationCfg(dt=cfg.dt, gravity=cfg.gravity))
    sim.enable_graph()
    return sim


@pytest.mark.parametrize("reserve,gap", [(2, 0.0), (4, 0.0), (4, 0.006)])
def test_field_disk_selective(reserve, gap):
    # The infinite plane crosses both blocks. The disk covers only one.
    a = (np.indices((4, 3, 3)).reshape(3, -1).T - [1.5, 1, 1]) * 0.008 + 0.3
    x = np.vstack((a, a + [0, 0.075, 0]))
    n = len(a)
    sim = _disk_world(x, np.repeat([0, 1], n), reserve)
    topo = Topology(sim)
    sim.step()
    for j in range(2):
        old = sim.worlds[0]
        before = old.model.mpm
        graph = sim.graph
        start = before.x.numpy()
        p = [0.3, 0.3 + 0.075 * j, 0.3]
        change = topo.cut(p, [1, 0, 0], material="mpm", radius=0.02, gap=gap)
        new = sim.worlds[0].model.mpm
        hit = np.arange(2 * n) // n == j
        assert new.fragment_count == j + 3
        assert (sim.graph is graph) == bool(not gap and reserve == 4)
        assert (change.side[~hit] == 0).all()
        assert len(np.unique(new.labels.numpy()[hit])) == 2
        np.testing.assert_array_equal(new.x.numpy()[~hit], start[~hit])
        expected = start + (gap / 2) * change.side[:, None] * np.array([1, 0, 0])
        np.testing.assert_allclose(new.x.numpy(), expected, atol=1e-7)
        assert topo.cut(p, [1, 0, 0], material="mpm", radius=0.02, gap=gap) is None
        np.testing.assert_array_equal(new.F.numpy(), before.F.numpy())
        sim.step()
        new.check()
    assert [(e.before, e.after) for e in topo.events] == [(2, 3), (3, 4)]


def test_field_disk_swept_obstruction():
    # The right half crosses a third particle and would end beyond it.
    x = np.array([[0.29, 0.3, 0.3], [0.31, 0.3, 0.3], [0.325, 0.3, 0.3]])
    sim = _disk_world(x, [0, 0, 1], 4)
    topo = Topology(sim)
    old = sim.worlds[0].model.mpm
    start = old.x.numpy()
    graph = sim.graph
    with pytest.raises(ValueError, match="fragment"):
        topo.cut([0.3] * 3, [1, 0, 0], material="mpm", radius=0.02, gap=0.06)
    assert sim.graph is graph and not topo.events and old.fragment_count == 2
    np.testing.assert_array_equal(old.x.numpy(), start)
    np.testing.assert_array_equal(old.labels.numpy(), [0, 0, 1])


def test_field_disk_taper_and_ligament():
    # The wide end overhangs the blade, but the entire section at the
    # blade lies within r = 0.012. A smaller disk leaves a ligament.
    x = np.array([[0.29, 0.3, 0.3], [0.32, 0.3, 0.3], [0.32, 0.33, 0.3]])
    sim = _disk_world(x, [0, 0, 0], 2)
    topo = Topology(sim)
    old = sim.worlds[0].model.mpm
    start = old.x.numpy()
    graph = sim.graph
    with pytest.raises(ValueError, match="disconnect"):
        topo.cut([0.3] * 3, [1, 0, 0], material="mpm", radius=0.008, gap=0)
    assert sim.graph is graph and not topo.events and old.fragment_count == 1
    np.testing.assert_array_equal(old.x.numpy(), start)
    np.testing.assert_array_equal(old.labels.numpy(), [0, 0, 0])
    hit = topo.cut([0.3] * 3, [1, 0, 0], material="mpm", radius=0.012, gap=0)
    np.testing.assert_array_equal(hit.side, [-1, 1, 1])
    np.testing.assert_array_equal(old.labels.numpy(), [0, 1, 1])
    sim.step()
    old.check()


def _ligament_scene(mixed=False, speed=0.15, reserve=1):
    from enjade import SolverSettings

    dp = 0.006
    mid = np.array([0.18] * 3)
    q = (np.indices((8, 16, 4)).reshape(3, -1).T - [3.5, 7.5, 1.5]) * dp + mid
    cfg = MPMSettings(
        nodes=31,
        spacing=0.012,
        dt=0.001,
        boundary=1,
        gravity=(0, 0, 0),
        field_capacity=reserve,
        active_node_capacity=2048,
    )
    v = np.zeros_like(q)
    v[:, 0] = speed * np.sign(q[:, 0] - mid[0])
    m = MPMAlgo(q, dp**3, v, settings=cfg, material=MPMClay())
    if mixed:
        model = Model.mesh(
            np.vstack([np.zeros(3), 0.04 * np.eye(3)]) + 0.07,
            tets=[[0, 1, 2, 3]],
            pinned=range(4),
            solid=(1e5, 0.3, 0),
            mpm=m,
        )
    else:
        model = Model.mesh([], mpm=m)
    sim = Simulation(
        model,
        cfg=SimulationCfg(
            dt=cfg.dt,
            gravity=cfg.gravity,
            solver=SolverSettings(hybrid_dat_coordinates="unit" if mixed else "auto"),
        ),
    )
    sim.enable_graph()
    return sim, q, mid, dp


@pytest.mark.parametrize("mixed", [False, True])
def test_field_ligament_load_and_recut(mixed):
    sim, q, mid, dp = _ligament_scene(mixed)
    top = Topology(sim)
    old = sim.worlds[0].model.mpm
    initial = old.x.numpy()
    blade = mid - [0, 8 * dp, 0]
    assert top.cut(blade, [1, 0, 0], radius=8 * dp, gap=0, material="mpm")
    m = sim.worlds[0].model.mpm
    np.testing.assert_array_equal(m.x.numpy(), initial)
    assert m.fragment_count == 1 and m.fields == 2
    links = m.ligament
    assert links is not None and len(links.edges) > 0
    assert not top.cut(blade, [1, 0, 0], radius=8 * dp, gap=0, material="mpm")
    left, right = links.edges.T
    assert np.all(np.linalg.norm((q[left] + q[right]) / 2 - blade, axis=1) > 8 * dp)
    for _ in range(15):
        sim.step()
    m.check()
    deformed = m.x.numpy().reshape(8, 16, 4, 3)
    opening = (deformed[4, :, :, 0] - deformed[3, :, :, 0]).mean(axis=1) - dp
    assert opening[:3].mean() > opening[-3:].mean() + 0.001
    assert abs(m.v.numpy()[q[:, 0] > mid[0], 0].mean()) < 0.14
    np.testing.assert_allclose(m.v.numpy().mean(0), 0, atol=0.002)
    state = {
        k: getattr(m, k).numpy()
        for k in ("x", "v", "F", "G", "plastic_volume", "accumulated")
    }
    assert top.cut(mid, [1, 0, 0], material="mpm")
    freed = sim.worlds[0].model.mpm
    assert freed.ligament is None and freed.fragment_count == 2
    assert [(e.before, e.after) for e in top.events] == [(1, 1), (1, 2)]
    for k, val in state.items():
        np.testing.assert_array_equal(getattr(freed, k).numpy(), val)
    sim.step()
    freed.check()


def test_ligament_write_failure_restores_captured_buffers(monkeypatch):
    sim, _, mid, dp = _ligament_scene(mixed=True, speed=0)
    top = Topology(sim)
    assert top.cut(mid - [0, 8 * dp, 0], [1, 0, 0], radius=8 * dp, material="mpm")
    grid = sim._solvers[0].assembly.solid_grid
    m = sim.world.model.mpm
    graph, links = sim.graph, m.ligament
    buffers = (*grid.bonds[:2], grid.bonds[-1], grid.roots, grid.adjacent)
    saved = [buf.numpy() for buf in buffers]
    update = type(grid).update_ligament

    def reject(self, new, particles):
        update(self, new, particles)
        if new is None:
            raise ValueError("rejected release")

    with monkeypatch.context() as patch:
        patch.setattr(type(grid), "update_ligament", reject)
        with pytest.raises(ValueError, match="rejected release"):
            top.cut(mid, [1, 0, 0], material="mpm")
    assert m.ligament is links and sim.graph is graph
    assert m.fragment_count == 1 and len(top.events) == 1
    for buf, prior in zip(buffers, saved):
        np.testing.assert_array_equal(buf.numpy(), prior)
    sim.step()
    m.check()


def test_field_ligament_operator():
    # Compare the analytic link force, Jacobi diagonal and a matrix-free
    # PCG direction with the dense host operator, including compression.
    from enjade.common.fields import Field

    sim, _, mid, dp = _ligament_scene(speed=0, reserve=4)
    assert Topology(sim).cut(mid - [0, 8 * dp, 0], [1, 0, 0], radius=8 * dp)
    w = sim.worlds[0]
    m = w.model.mpm
    a = sim._solvers[0].assembly
    for stage in a.transfer_in:
        stage()
    n = int(a.grid.layout.numpy()[0])
    grid = a.solid_grid
    mapped = a.grid.mapped.numpy()
    weights = m.embedding_state.weights.numpy()
    i, j = m.ligament.edges.T
    rest, k = m.ligament.law.astype(float).T
    at = w.position_data.numpy()
    samples = at[m.nodes : m.fem_offset]
    samples[:, 0] += (
        np.sign(samples[:, 0] - mid[0]) * (samples[:, 1] - mid[1] - 0.02) * 0.025
    )
    w.position_data.copy_(at)
    dist = samples[i].astype(float) - samples[j]
    length = np.linalg.norm(dist, axis=1)
    normals = dist / length[:, None]
    assert np.min(length - rest) < 0 < np.max(length - rest)
    delta = np.maximum(0.0, 1 - rest / length)
    H = k[:, None, None] * (
        delta[:, None, None] * np.eye(3)
        + (1 - delta[:, None, None]) * normals[:, :, None] * normals[:, None, :]
    )
    J = np.zeros((len(i), n))
    for ids, sign in ((i, 1), (j, -1)):
        mask = mapped[ids] >= 0
        np.add.at(
            J, (np.nonzero(mask)[0], mapped[ids][mask]), sign * weights[ids][mask]
        )
    rhs = J.T @ ((k * (rest - length))[:, None] * normals)
    diag = np.einsum("ei,eab->iab", J**2, H)
    # This test replays just assembly, without the prediction stage.
    inertia_offset = int(w.integers.numpy()[Field.inertia])
    w.scalars[inertia_offset : inertia_offset + 3 * n].copy_(at[:n].ravel())
    grid.args.bonds = 0
    grid.prepare()
    before = a.data.inverse.numpy()[: 3 * n, 3:].reshape(n, 3, 3)
    ref = a.data.rhs.numpy()[: 3 * n].reshape(n, 3)
    grid.args.bonds = len(i)
    grid.prepare()
    after = a.data.inverse.numpy()[: 3 * n, 3:].reshape(n, 3, 3)
    diff = a.data.rhs.numpy()[: 3 * n].reshape(n, 3) - ref
    np.testing.assert_allclose(after - before, diag, atol=0.003, rtol=3e-5)
    np.testing.assert_allclose(diff, rhs, atol=1e-7, rtol=5e-5)
    # Isolate the link operator plus inertia.
    grid.tangent.zero_()
    mass_offset = int(w.integers.numpy()[Field.particle_mass])
    mass = (
        w.scalars.numpy()[mass_offset : mass_offset + n].astype(float)
        / m.settings.dt**2
    )
    diag += mass[:, None, None] * np.eye(3)
    inv = a.data.inverse.numpy()
    inv[: 3 * n, 3:] = diag.reshape(-1, 3)
    a.data.inverse.copy_(inv)
    force = a.data.rhs.numpy()
    force[: 3 * n] = rhs.ravel()
    a.data.rhs.copy_(force)
    grid._run(3, 1)
    u = np.linalg.solve(diag, rhs[:, :, None])[:, :, 0]
    pu = mass[:, None] * u + J.T @ np.einsum("eij,ej->ei", H, J @ u)
    expected = u * (np.sum(u * rhs) / np.sum(u * pu))
    np.testing.assert_allclose(
        a.data.solution.numpy()[:n, :, 0], expected, atol=2e-8, rtol=1e-4
    )


def test_field_ligament_cross_cut_and_mixed_history():
    # A horizontal through cut intersects the intact part of a vertical
    # notch. It removes crossing links without creating new ones. The
    # two resulting pieces each contain a connected pair of fields.
    sim, q, mid, dp = _ligament_scene(mixed=True, speed=0, reserve=4)
    top = Topology(sim)
    assert top.cut(mid - [0, 8 * dp, 0], [1, 0, 0], radius=8 * dp, material="mpm")
    m = sim.worlds[0].model.mpm
    old = m.ligament
    assert old is not None and m.fragment_count == 1
    before = m.x.numpy()
    plane = mid + [0, 4 * dp, 0]
    assert top.cut(plane, [0, 1, 0], material="mpm")
    m = sim.worlds[0].model.mpm
    np.testing.assert_array_equal(before, m.x.numpy())
    side = before[:, 1] < plane[1]
    i, j = old.edges.T
    keep = side[i] == side[j]
    assert keep.any() and not keep.all()
    np.testing.assert_array_equal(m.ligament.edges, old.edges[keep])
    np.testing.assert_array_equal(m.ligament.law, old.law[keep])
    assert m.fragment_count == 2 and len(np.unique(m.labels.numpy())) == 4
    for _ in range(3):
        sim.step()
    m.check()
    # Rebuild the independent tetrahedron, then replay a partial reset.
    graph = sim.graph
    with pytest.raises(ValueError, match="positive opening"):
        top.cut([0.08, 0.07, 0.07], [1, 0, 0], material="fem", gap=0)
    assert sim.graph is graph and sim.worlds[0].model.mpm is m and len(top.events) == 2
    assert top.cut([0.08, 0.07, 0.07], [1, 0, 0], material="fem")
    updated = sim.worlds[0].model.mpm
    assert updated.fragment_count == 2
    np.testing.assert_array_equal(updated.ligament.edges, m.ligament.edges)
    np.testing.assert_array_equal(
        updated.material_reference.numpy(), q.astype(np.float32)
    )
    sim.step()
    sim.reset([0])
    sim.step()
    updated.check()
    assert top.cut(mid, [1, 0, 0], material="mpm")
    freed = sim.worlds[0].model.mpm
    assert freed.ligament is None and freed.fragment_count == 4
    sim.step()
    freed.check()


def test_field_ligament_completion_opening():
    sim, q, mid, dp = _ligament_scene(mixed=True, speed=0)
    top = Topology(sim)
    blade = mid - [0, 8 * dp, 0]
    graph = sim.graph
    with pytest.raises(ValueError, match="surviving ligament"):
        top.cut(blade, [1, 0, 0], radius=8 * dp, gap=dp, material="mpm")
    assert not top.events and sim.graph is graph
    assert top.cut(blade, [1, 0, 0], radius=8 * dp, material="mpm")
    first = sim.worlds[0].model.mpm
    assert first.fragment_count == 1
    event = top.cut(mid, [1, 0, 0], gap=dp, material="mpm")
    m = sim.worlds[0].model.mpm
    assert m.ligament is None and m.fragment_count == 2
    assert np.array_equal(event.side, np.sign(q[:, 0] - mid[0]))
    np.testing.assert_allclose(
        m.x.numpy(), q + event.side[:, None] * [0.5 * dp, 0, 0], atol=1e-7
    )
    sim.step()
    m.check()


@pytest.mark.parametrize("speed", [0.0, 0.18])
def test_field_ligament_tensile_failure(speed):
    sim, q, mid, dp = _ligament_scene(mixed=True, speed=speed)
    top = Topology(sim)
    assert top.cut(mid - [0, 8 * dp, 0], [1, 0, 0], radius=8 * dp, material="mpm")
    m = sim.worlds[0].model.mpm
    graph = sim.graph
    threshold = 0.02
    links = m.ligament
    original = len(links.edges)
    removed = 0
    for _ in range(24):
        sim.step()
        m.check()
        before = m.ligament
        x = m.x.numpy().astype(float)
        v = m.v.numpy()
        event = top.fracture(ligament_strain=threshold, material="mpm")
        assert sim.graph is graph
        if before is None:
            assert event is None
            continue
        i, j = before.edges.T
        l = np.linalg.norm(x[i] - x[j], axis=1)
        rest, k = before.law.T
        drop = np.log(l / rest) > threshold
        if not np.any(drop):
            assert event is None and m.ligament is before
            continue
        assert event is not None
        np.testing.assert_array_equal(event.edges, before.edges[drop])
        assert (event.log_strain > threshold).all()
        assert event.released_energy == pytest.approx(
            0.5 * np.sum(k[drop] * (l[drop] - rest[drop]) ** 2)
        )
        removed += drop.sum()
        if m.ligament is not None:
            np.testing.assert_array_equal(m.ligament.edges, before.edges[~drop])
        np.testing.assert_array_equal(v, m.v.numpy())
        np.testing.assert_array_equal(x, m.x.numpy())
    assert (removed > 0) == bool(speed)
    assert removed + (0 if m.ligament is None else len(m.ligament.edges)) == original
    assert m.fragment_count == (2 if removed == original else 1)
    assert top.events[-1].after == m.fragment_count


def test_swept_blade_material_history():
    sim, q, mid, dp = _ligament_scene(True, speed=0)
    top = Topology(sim)
    lo = mid - [0, 12 * dp, 0]
    hi = mid + [0, 12 * dp, 0]
    opts = dict(normal=[1, 0, 0], radius=1.7 * dp, gap=0, material="mpm")
    for point in [lo, hi]:
        assert top.cut(point, **opts) is None
    with pytest.raises(ValueError, match="cutting plane"):
        top.cut(lo, end=hi + [dp, 0, 0], **opts)
    assert not top.events
    assert top.cut(lo, end=mid, **opts)
    m = sim.worlds[0].model.mpm
    assert m.fragment_count == 1
    links = m.ligament
    assert links is not None and len(links.edges)
    a, b = q[links.edges].transpose(1, 0, 2)
    assert np.all((a[:, 1] + b[:, 1]) / 2 > mid[1])
    assert top.cut(mid, end=lo, **opts) is None
    graph = sim.graph
    assert top.cut(mid, end=hi, **opts)
    assert m.fragment_count == 2 and m.ligament is None and sim.graph is graph
    np.testing.assert_allclose(m.x.numpy(), q, atol=1e-7)
    assert len(top.events) == 2
    sim.step()
    m.check()


def test_swept_blade_rod():
    q = np.linspace([0, 0, 0.2], [0.2, 0, 0.2], 21)
    rod = CudaRod(CosseratMaterial().create_rod(q), 0.002, contact=True)
    top = Topology(rod)
    start, end = [0.105, -0.03, 0.2], [0.105, 0.03, 0.2]
    for p in [start, end]:
        assert top.cut(p, [1, 0, 0], radius=0.003) is None
    mass = rod.mass.sum()
    top.cut(start, [1, 0, 0], end=end, radius=0.003, gap=0.0018)
    assert len(rod.rods) == 2 and len(top.events) == 1
    np.testing.assert_allclose(rod.mass.sum(), mass, rtol=1e-6)
    rod.step()
    rod.download()


def test_swept_blade_tet():
    q = np.vstack([np.zeros(3), 0.1 * np.eye(3)])
    sim = Simulation(
        Model.mesh(q, tets=[[0, 1, 2, 3]], solid=(1e5, 0.3, 0), mass=[0.1] * 4),
        cfg=SimulationCfg(gravity=(0, 0, 0)),
    )
    top = Topology(sim)
    start, end = [0.04, -0.12, 0.03], [0.04, 0.2, 0.03]
    for p in [start, end]:
        assert top.cut(p, [1, 0, 0], radius=0.04) is None
    match = top.cut(start, [1, 0, 0], end=end, radius=0.04)
    assert len(match.parents) == 4
    assert len(top.events) == 1
    np.testing.assert_allclose(
        sim.worlds[0].model.data.particle_mass.numpy().sum(), 0.4, atol=1e-6
    )
    sim.step()


@pytest.mark.parametrize("swept", [False, True])
def test_field_disk_oblique_crossing(swept):
    # Neither endpoint of the material segment projects into the blade.
    # The center of this link still intersects the disk or sweep.
    x = np.array([[0.297, 0.297, 0.3], [0.303, 0.303, 0.3]])
    sim = _disk_world(x, [0, 0], 2)
    top = Topology(sim)
    opts = dict(normal=[1, 0, 0], material="mpm", radius=0.001, gap=0)
    start = [0.3, 0.3, 0.28 if swept else 0.3]
    end = [0.3, 0.3, 0.32] if swept else None
    assert top.cut([0.3, 0.302, 0.3], **opts) is None
    result = top.cut(start, end=end, **opts)
    np.testing.assert_array_equal(result.side, [-1, 1])
    assert sim.worlds[0].model.mpm.fragment_count == 2
    sim.step()


def test_rod_cut_keeps_other_strand_contact():
    from solver_helpers import box

    material = CosseratMaterial(radius=0.004)
    strands = [
        material.create_rod(np.linspace([-0.016, y, 0.025], [0.016, y, 0.025], 5))
        for y in (0.08, 0.0)
    ]
    s = CudaRod(strands, 0.002, obstacles=[box("static", center=(0, 0, 0))])
    for _ in range(12):
        s.step()
    s.download()
    old = s.simulation.world
    before = old.contact_snapshot(forces_only=True)
    assert len(before["keys"]) > 0 and np.linalg.norm(before["lam"]) > 0
    s.cut(2, strand=0)
    current = s.simulation.world
    after = current.contact_snapshot(forces_only=True)
    shift = current.n - old.n
    ids = before["ids"]
    assert (ids[ids >= 0] >= 5 * s.k).all()
    np.testing.assert_array_equal(after["ids"], np.where(ids >= 0, ids + shift, ids))
    for key in ("weights", "normals", "lam", "stiffness"):
        np.testing.assert_array_equal(after[key], before[key])
    s.step()
    s.download()
    assert np.isfinite(s.fit_error)


@pytest.mark.parametrize("skin", [False, True])
def test_fem_opening_sweeps_mpm_collision_geometry(skin):
    q = np.vstack([np.zeros(3), np.eye(3) * 0.10]) + 0.2
    model = Model.mesh(q, tets=[[0, 1, 2, 3]], solid=(1e5, 0.3, 0))
    cfg = MPMSettings(
        nodes=17,
        spacing=0.04,
        boundary=1,
        dt=0.002,
        gravity=(0, 0, 0),
    )
    points = q * 0.12 + [0.314, 0.18, 0.18]
    m = MPMAlgo(points, 0.008**3, settings=cfg, material=MPMClay())
    if skin:
        model.add_mpm(m, points, [[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]])
    else:
        model.add_mpm(m)
    sim = Simulation(model, cfg=SimulationCfg(dt=cfg.dt, gravity=cfg.gravity))
    sim.enable_graph()
    old, graph = sim.world, sim.graph
    x = m.x.numpy()
    top = Topology(sim)
    with pytest.raises(ValueError, match="opening intersects"):
        top.cut([0.24, 0, 0], [1, 0, 0], gap=0.23, material="fem")
    assert not top.events and sim.world is old and sim.graph is graph
    np.testing.assert_array_equal(m.x.numpy(), x)
    assert top.cut([0.24, 0, 0], [1, 0, 0], gap=0.005, material="fem")
    np.testing.assert_array_equal(sim.world.model.mpm.x.numpy(), x)
    sim.step()
    sim.world.model.mpm.check()


@pytest.mark.parametrize("fraction", [0.0, 0.37, 1.0])
def test_rod_cut_point_loads_nonuniform_sections(fraction):
    material = CosseratMaterial()
    q = np.zeros((6, 3))
    q[:, 0] = [0, 0.012, 0.021, 0.042, 0.057, 0.081]
    s = CudaRod([material.create_rod(q + [0, i, 0]) for i in range(3)], 0.002)
    f = np.arange(54, dtype=float).reshape(-1, 3) * 0.0001
    t = f[:, ::-1] * 0.0003
    s.set_load(forces=f, torques=t, gravity=0)
    s.cut(2, fraction, strand=1, gap=0)
    nodes = np.vstack([r.x for r in s.rods])
    ids = np.vstack([q + [0, i, 0] for i in range(3)])
    for old, new in ((f, s.forces), (t, s.torques)):
        matched = np.zeros(len(nodes), bool)
        for p, value in zip(ids, old, strict=True):
            rows = np.linalg.norm(nodes - p, axis=1) < 1e-9
            matched |= rows
            assert rows.any()
            m = s.mass[rows]
            np.testing.assert_allclose(new[rows], m[:, None] * value / m.sum())
        np.testing.assert_array_equal(new[~matched], 0)



@pytest.mark.parametrize("reserve", [2, 4])
@pytest.mark.parametrize("offset", [0.0, 0.01])
def test_particle_opening_balances_each_parent_and_child(reserve, offset):
    # Opposite eccentricities cancel globally. Per-parent checks expose drift.
    block = (np.indices((4, 3, 3)).reshape(3, -1).T - [1.5, 1, 1]) * 0.01
    x = np.vstack(
        (block + [0.3 - offset, 0.27, 0.3], block + [0.3 + offset, 0.37, 0.3])
    )
    labels = np.repeat([0, 1], len(block))
    sim = _disk_world(x, labels, reserve)
    s = sim.world.model.mpm
    q, mass = s.x.numpy().astype(float), s.mass.numpy().astype(float)
    v = np.cross([0.3, -0.5, 2.2], q - 0.3) + [0.22, -0.6, 0.13]
    s.v.copy_(v)
    v = s.v.numpy().astype(float)
    tail = sim.world.positions()[s.fem_offset :]
    event = Topology(sim).cut([0.3] * 3, [1, 0, 0], gap=0.008, material="mpm")
    w = sim.world
    new = w.model.mpm
    assert new.fragment_count == 4
    pos = new.x.numpy().astype(float)
    vel = new.v.numpy().astype(float)
    np.testing.assert_array_equal(w.positions()[new.fem_offset :], tail)
    for i in range(2):
        ids = labels == i
        m = mass[ids]
        center = np.average(q[ids], axis=0, weights=m)
        np.testing.assert_allclose(
            np.average(pos[ids], axis=0, weights=m), center, atol=2e-8, rtol=0
        )
        old_L = np.average(np.cross(q[ids] - center, v[ids]), axis=0, weights=m)
        new_L = np.average(np.cross(pos[ids] - center, vel[ids]), axis=0, weights=m)
        np.testing.assert_allclose(new_L, old_L, atol=1e-8, rtol=0)
        for side in (-1, 1):
            child = ids & (event.side == side)
            np.testing.assert_allclose(
                np.average(vel[child] - v[child], axis=0, weights=mass[child]),
                0,
                atol=4e-8,
            )
    np.testing.assert_array_equal(w.velocities()[new.nodes : new.fem_offset], vel)
    np.testing.assert_array_equal(new.G.numpy(), s.G.numpy())
    sim.step()
    new.check()
    sim.reset([0])
    np.testing.assert_array_equal(new.v.numpy(), vel)


def test_particle_opening_rejects_crossing_other_moving_parent():
    # Both fields intersect the blade. The left side of the second field
    # would overtake the left side of the first during a 60 mm opening.
    q = np.array(
        [
            [0.275, 0.3, 0.3],
            [0.275, 0.31, 0.3],
            [0.275, 0.32, 0.3],
            [0.31, 0.31, 0.3],
            [0.29, 0.3, 0.3],
            [0.31, 0.3, 0.3],
            [0.32, 0.3, 0.3],
            [0.33, 0.3, 0.3],
        ]
    )
    sim = _disk_world(q, np.repeat([0, 1], 4), 4)
    topo, graph, original = Topology(sim), sim.graph, sim.world.model.mpm
    with pytest.raises(ValueError, match="fragment"):
        topo.cut([0.3] * 3, [1, 0, 0], gap=0.06, material="mpm")
    assert sim.graph is graph and not topo.events
    assert sim.world.model.mpm is original
    np.testing.assert_array_equal(original.x.numpy(), q.astype(np.float32))
    sim.step()
    original.check()


def test_particle_opening_singletons_and_fixed_plane():
    # Both parent fields split. Only the lower field needs a support shift.
    # Singleton fragments cannot spin and must retain their own velocities.
    cfg = MPMSettings(
        nodes=17,
        spacing=0.04,
        gravity=(0, 0, 0),
        dt=0.002,
        field_capacity=4,
    )
    x = np.array(
        [
            [0.2, 0.3, 0.292],
            [0.2, 0.3, 0.318],
            [0.4, 0.3, 0.299],
            [0.4, 0.3, 0.318],
        ]
    )
    v = np.array([[0.25, -0.12, 0.0], [-0.31, 0.24, 0.0]] * 2)
    m = MPMAlgo(x, 0.01**3, v, material=MPMClay(), settings=cfg, fragments=[0, 0, 1, 1])
    sim = Simulation(
        Model.mesh([], mpm=m, planes=[[0, 0, 1, 0.285]]),
        cfg=SimulationCfg(dt=cfg.dt, gravity=cfg.gravity),
    )
    f = np.arange(12).reshape(4, 3).astype(np.float32) * 1e-6
    sim.world.force[m.nodes : m.fem_offset].copy_(f)
    assert Topology(sim).cut([0, 0, 0.30], [0, 0, 1], gap=0.012)
    new = sim.world.model.mpm
    np.testing.assert_allclose(
        new.x.numpy()[:, 2], [0.2905, 0.3285, 0.293, 0.324], atol=5e-8, rtol=0
    )
    np.testing.assert_array_equal(new.v.numpy(), v.astype(np.float32))
    np.testing.assert_array_equal(
        sim.world.force[new.nodes : new.fem_offset].numpy(), f
    )
    sim.step()
    new.check()


def test_ligament_opening_preserves_rotating_parent():
    sim, q, mid, dp = _ligament_scene(mixed=True, speed=0)
    top = Topology(sim)
    assert top.cut(mid - [0, 8 * dp, 0], [1, 0, 0], radius=8 * dp, material="mpm")
    m = sim.world.model.mpm
    assert m.fragment_count == 1 and m.ligament is not None
    m.v.copy_(np.cross([0.0, -3.0, 2.0], m.x.numpy() - mid))
    x = m.x.numpy().astype(float)
    v = m.v.numpy().astype(float)
    before = np.cross(x - mid, v).mean(axis=0)
    assert top.cut(mid, [1, 0, 0], material="mpm", gap=dp)
    new = sim.world.model.mpm
    assert new.fragment_count == 2 and new.ligament is None
    u = new.v.numpy().astype(float)
    after = np.cross(new.x.numpy() - mid, u).mean(axis=0)
    np.testing.assert_allclose(after, before, atol=1e-9)
    for mask in (x[:, 0] < mid[0], x[:, 0] >= mid[0]):
        np.testing.assert_allclose((u - v)[mask].mean(axis=0), 0, atol=1e-8)
    sim.step()
    new.check()


@pytest.mark.parametrize("reserve", [2, 4])
def test_particle_opening_preserves_sample_commands(reserve):
    # The same input contract applies to a reserve hit and a grid expansion.
    a = (np.indices((4, 3, 3)).reshape(3, -1).T - [1.5, 1, 1]) * 0.008 + 0.3
    x = np.vstack((a, a + [0, 0.075, 0]))
    n = len(a)
    sim = _disk_world(x, np.repeat([0, 1], n), reserve)
    old = sim.world
    m = old.model.mpm
    q = old.positions()
    v = old.velocities()
    q[m.nodes + n : m.fem_offset, 2] += np.float32(0.0001)
    v[m.nodes + n : m.fem_offset] = [0.1, 0.2, 0.3]
    old.set_kinematics(q, v)
    targets = q.copy()
    targets[m.nodes :] += np.float32([0.001, -0.003, 0.005])
    old.set_targets(targets)
    event = Topology(sim).cut(
        [0.3] * 3, [1, 0, 0], material="mpm", radius=0.02, gap=0.006
    )
    assert np.all(event.side[n:] == 0)
    new = sim.world.model.mpm
    current = sim.world.target.numpy()[new.nodes :]
    np.testing.assert_array_equal(current[n:], targets[m.nodes + n :])
    np.testing.assert_array_equal(
        sim.world.positions()[new.nodes + n :], q[m.nodes + n :]
    )
    np.testing.assert_array_equal(new.v.numpy()[n:], m.v.numpy()[n:])
    np.testing.assert_array_equal(
        sim.world.velocities()[new.nodes + n :], v[m.nodes + n :]
    )
    np.testing.assert_allclose(
        current[:n] - new.x.numpy()[:n],
        targets[m.nodes : m.nodes + n] - q[m.nodes : m.nodes + n],
        atol=3e-8,
        rtol=0,
    )
    sim.step()
    new.check()


@pytest.mark.parametrize("pinned", [False, True])
def test_rod_opening_above_support(pinned):
    material = CosseratMaterial(radius=0.002)
    q = np.linspace([0, 0, 0.0005], [0, 0, 0.1005], 11)
    r = material.create_rod(q, pinned=[10] if pinned else [])
    s = CudaRod(r, 0.002, ground=True)
    top = Topology(s)
    graph = s.graph
    if pinned:
        with pytest.raises(ValueError, match="clamp"):
            top.cut([0, 0, 0.0505], [0, 0, 1], gap=0.006)
        assert s.graph is graph and not top.events
        np.testing.assert_allclose(s.download()[0].x, q, atol=1e-12)
    else:
        event = top.cut([0, 0, 0.0505], [0, 0, 1], gap=0.006)
        a, b = event
        assert b.x[0, 2] - a.x[-1, 2] == pytest.approx(0.006)
        low = s.simulation.world.positions()[:, 2].min()
        assert low >= 0.02 * material.radius - 1e-9
        # The initial gap is just below the force radius. Do not push the
        # lower tip any farther into contact or lift it artificially.
        assert low == pytest.approx(q[0, 2], abs=1e-9)
        s.reset()
        assert s.simulation.world.positions()[:, 2].min() == pytest.approx(low)
    s.step()
    s.download()


def test_rod_opening_sweeps_other_strand():
    material = CosseratMaterial(radius=0.002)
    q = np.linspace([0, 0, 0.02], [0.10, 0, 0.02], 11)
    other = np.linspace([0.11, -0.03, 0.02], [0.11, 0.03, 0.02], 7)
    s = CudaRod([material.create_rod(x) for x in (other, q)], 0.002, contact=True)
    graph = s.graph
    top = Topology(s)
    with pytest.raises(ValueError, match="opening"):
        top.cut([0.05, 0, 0], [1, 0, 0], index=1, gap=0.04)
    assert s.graph is graph and not top.events
    np.testing.assert_allclose(s.download()[1].x, q, atol=1e-12)
    assert top.cut([0.05, 0, 0], [1, 0, 0], index=1, gap=0.004)
    np.testing.assert_allclose(s.download()[0].x, other, atol=1e-12)
    s.step()
    s.download()


@pytest.mark.parametrize("gap", [0.0, 0.00005])
def test_contact_rod_opening_rejects_overlapping_caps(gap):
    q = np.linspace([0, 0, 0.2], [0.1, 0, 0.2], 11)
    r = CosseratMaterial(radius=0.002).create_rod(q)
    s = CudaRod(r, 0.002, contact=True)
    graph = s.graph
    with pytest.raises(ValueError, match="opening"):
        s.cut(4, gap=gap)
    assert s.graph is graph and len(s.rods) == 1
    s.step()
    s.download()



def test_tet_opening_respects_explicit_plane_radius():
    from enjade import ContactSettings

    q = np.vstack([np.zeros(3), 0.1 * np.eye(3)]) + 0.023
    model = Model.mesh(
        q,
        tets=[[0, 1, 2, 3]],
        solid=(1e5, 0.3, 0),
        collision_thickness=0.001,
        planes=[[0, 0, 1, 0.02]],
        contact=ContactSettings(plane_radius=0.0012),
    )
    sim = Simulation(model, cfg=SimulationCfg(gravity=(0, 0, 0)))
    event = Topology(sim).cut([0.04] * 3, [0, 0, 1], gap=0.006)
    assert event is not None
    assert sim.world.positions()[:, 2].min() == pytest.approx(0.0222, abs=1e-8)
    sim.step()


@pytest.mark.parametrize("kind", ["tet", "shell", "fiber", "rod", "mpm"])
def test_split_no_impulse_between_children(kind):
    """All discretizations retain each child's inherited linear momentum."""
    from enjade import ContactSettings, FiberMaterial, ShellMaterial

    q = np.vstack((np.zeros(3), np.eye(3) * 0.1)) + 0.25
    point = [0.287, 0.25, 0.25]
    normal = [1, 0, 0]
    gap = 0.004

    def motion(x):
        return np.cross([1.1, -1.3, 2.7], x - 0.25) + [0.17, 0.05, -0.13]

    def check(mass, v, expected):
        error = np.average(v - expected, axis=0, weights=mass)
        np.testing.assert_allclose(error, 0, atol=4e-8)

    if kind == "rod":
        r = CosseratMaterial().create_rod(np.linspace(q[0], q[1], 9))
        r.v = motion(r.x)
        a, b = r.cut(2, 0.96, gap=gap)
        center = np.array(point)
        check(a.mass, a.v, motion(np.vstack((r.x[:3], center))))
        check(b.mass, b.v, motion(np.vstack((center, r.x[3:]))))
        return

    contact = ContactSettings(self_contact=False)
    if kind == "mpm":
        x = np.vstack([q, q + [0.02, 0.01, 0.01]])
        m = MPMAlgo(
            x,
            0.01**3,
            motion(x),
            material=MPMClay(),
            settings=MPMSettings(
                nodes=17,
                spacing=0.04,
                gravity=(0, 0, 0),
                field_capacity=2,
            ),
        )
        model = Model.mesh([], mpm=m, contact=contact)
        sim = Simulation(
            model,
            cfg=SimulationCfg(
                dt=m.settings.dt, gravity=m.settings.gravity, sweeps=m.settings.sweeps
            ),
        )
        event = Topology(sim).cut(point, normal, gap=gap)
        assert event is not None
        m = sim.world.model.mpm
        for side in (-1, 1):
            ids = event.side == side
            check(m.mass.numpy()[ids], m.v.numpy()[ids], motion(x[ids]))
        return

    if kind == "tet":
        model = Model.mesh(
            q, tets=[[0, 1, 2, 3]], mass=[0.3, 0.1, 0.1, 0.2], contact=contact
        )
    else:
        q = q[:3]
        material = FiberMaterial() if kind == "fiber" else ShellMaterial()
        kwargs = {"direction": [1, 0, 0]} if kind == "fiber" else {}
        model = material.create_model(q, [[0, 1, 2]], contact=contact, **kwargs)
    sim = Simulation(model)
    sim.world.set_kinematics(q, motion(q))
    event = Topology(sim).cut(point, normal, gap=gap)
    data = sim.world.model.data
    cells = (data.tet_indices if kind == "tet" else data.tri_indices).numpy()
    for side in (-1, 1):
        ids = np.unique(cells[event.side == side])
        check(
            data.particle_mass.numpy()[ids],
            sim.world.velocities()[ids],
            event.interpolate(motion(q))[ids],
        )


def test_cut_preserves_contact_behind_internal_rod_clamp():
    """Opening the far side of a support leaves the loaded span in place."""
    from solver_helpers import box

    line = np.linspace([-0.016, 0, 0.025], [0.096, 0, 0.025], 15)
    rod = CosseratMaterial(radius=0.004).create_rod(line, pinned=[7])
    s = CudaRod(rod, 0.002, obstacles=[box("static", center=(0, 0, 0))])
    for _ in range(12):
        s.step()
    s.download()
    old = s.simulation.world
    q = s.vertices.copy()
    before = old.contact_snapshot(forces_only=True)
    assert np.linalg.norm(before["lam"]) > 0
    s.cut(11, gap=0.0018)
    s.download()
    now = s.simulation.world
    after = now.contact_snapshot(forces_only=True)
    np.testing.assert_array_equal(s.vertices[: 8 * s.k], q[: 8 * s.k])
    assert np.linalg.norm(s.vertices[9 * s.k] - q[9 * s.k]) > 0
    ids = before["ids"]
    np.testing.assert_array_equal(
        after["ids"], np.where(ids >= len(q), ids + now.n - old.n, ids)
    )
    for key in ("weights", "normals", "lam", "stiffness"):
        np.testing.assert_array_equal(after[key], before[key])
    s.step()
    s.download()
    assert np.isfinite(s.fit_error)


@pytest.mark.parametrize("motion", [0.0, 0.5, 1.0])
@pytest.mark.parametrize("count", [1, 32])
def test_relative_opening_near_rounded_edge(motion, count):
    from enjade.model.opening import check_sample_sweeps, OpeningConflict

    # The relative path passes the edge at sqrt(.02), halfway through.
    tri = np.array([[0.0, 0, 0], [1, 0, 0], [0, 1, 0]])
    a = np.array([[0.45, -0.2, 0]])
    delta = np.array([[0.0, 0.2, -0.2]])
    b = a + motion * delta
    start = np.broadcast_to(tri, (count, 3, 3))
    end = start - (1 - motion) * delta
    skin = np.full(count, 0.01)
    check_sample_sweeps(a, b, np.array([0.12]), start, end, skin)
    with pytest.raises(OpeningConflict, match="clearance"):
        check_sample_sweeps(a, b, np.array([0.14]), start, end, skin)


def test_deforming_face_cannot_sweep_through_stationary_point():
    from enjade.model.opening import check_sample_sweeps, OpeningConflict

    tri = np.array([[[0.0, 0, 0], [1.0, 0, 0], [0, 1.0, 0]]])
    end = tri.copy()
    end[0, 0, 2] = 1.0
    sample = np.array([[0.1, 0.1, 0.4]])
    with pytest.raises(OpeningConflict, match="clearance"):
        check_sample_sweeps(
            sample, sample, np.array([0.01]), tri, end, np.array([0.01])
        )
