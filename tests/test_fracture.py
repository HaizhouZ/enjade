import numpy as np
import pytest
from solver_helpers import seed_crack

from enjade import (
    FiberMaterial,
    Model,
    Plasticity,
    RodMaterial,
    Simulation,
    SimulationCfg,
    Topology,
)

Q = np.vstack((np.zeros(3), np.eye(3) * 0.1))
CFG = SimulationCfg(gravity=(0, 0, 0))


def solid(H=3000):
    return Model.mesh(
        Q,
        tets=[[0, 1, 2, 3]],
        pinned=range(4),
        solid=(1e5, 0.3, 0),
        plasticity=Plasticity(yield_stress=1000, hardening=H),
    )


@pytest.mark.parametrize("H", [0, 3000])
def test_j2_objective_and_isochoric(H):
    m = solid(H)
    sim = Simulation(m, cfg=CFG, num_envs=3)
    sim.enable_graph()
    S = np.array([[1, 0.32, 0.05], [0, 1, 0.07], [0, 0, 1]])
    R = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
    for w, F in zip(sim.worlds, [S, R @ S, 1.2 * np.eye(3)]):
        w.set_targets(Q @ F.T)
    sim.step()
    a, b, c = [w.reference_snapshot() for w in sim.worlds]
    field = "equivalent_plastic_strain"
    assert c[field][0] == 0
    np.testing.assert_allclose(a["tet_poses"], b["tet_poses"], atol=2e-5)
    alpha = a[field][0]
    assert alpha > 0
    inv_fp = 0.1 * a["tet_poses"][0]
    assert np.linalg.det(inv_fp) == pytest.approx(1, abs=2e-5)
    Fe = S @ inv_fp
    B = Fe @ Fe.T
    tau = (1e5 / 2.6) * (B - np.trace(B) / 3 * np.eye(3))
    assert np.linalg.norm(tau) * np.sqrt(1.5) == pytest.approx(
        1000 + H * alpha, abs=0.2
    )
    sim.reset([1])
    assert sim.worlds[1].reference_snapshot()[field][0] == 0
    assert sim.worlds[0].reference_snapshot()[field][0] == alpha


@pytest.mark.parametrize("failure", ["migration", "capture"])
def test_cut_publication_rolls_back(monkeypatch, failure):
    from enjade.contact import remap

    sim = Simulation(solid(), cfg=CFG)
    sim.enable_graph()
    before, graph = sim.world, sim.graph
    editor = sim.topology

    def fail(*args, **kwargs):
        assert sim.world is not before
        raise RuntimeError("failed staged edit")

    with monkeypatch.context() as patch:
        if failure == "migration":
            patch.setattr(remap, "restore_coupling", fail)
        else:
            patch.setattr(sim, "enable_graph", fail)
        with pytest.raises(RuntimeError, match="failed staged edit"):
            seed_crack(editor, [0.031, 0, 0], [1, 1, 0])
    assert sim.world is before and sim.graph is graph and not editor.events
    sim.step()
    assert seed_crack(editor, [0.031, 0, 0], [1, 1, 0]) is not None


def test_tet_cut_preserves_history(tmp_path):
    sim = Simulation(solid(), cfg=CFG)
    sim.enable_graph()
    w = sim.worlds[0]
    w.set_targets(Q * [1.2, 1, 1])
    sim.step()
    history = w.reference_snapshot()
    result = seed_crack(sim.topology, [0.031, 0, 0], [1, 1, 0])
    assert len(result.parents) == 6
    w = sim.worlds[0]
    np.testing.assert_allclose(w.model.data.particle_mass.numpy().sum(), 0.004)
    q = w.positions()[w.model.data.tet_indices.numpy()]
    Fe = (q[:, 1:] - q[:, :1]).transpose(0, 2, 1) @ w.reference_snapshot()["tet_poses"]
    expected = np.diag([0.12, 0.1, 0.1]) @ history["tet_poses"][0]
    np.testing.assert_allclose(Fe, np.broadcast_to(expected, Fe.shape), atol=2e-6)
    for _ in range(3):
        sim.step()
    path = tmp_path / "cut.npz"
    w.model.save(path)
    sim = Simulation(Model.load(path), cfg=CFG)
    sim.reset([0])
    np.testing.assert_allclose(
        sim.worlds[0].reference_snapshot()["equivalent_plastic_strain"],
        history["equivalent_plastic_strain"][0],
    )
    sim.step()


@pytest.mark.parametrize("paper", [False, True])
def test_separated_strands(paper):
    if paper:
        sheet = FiberMaterial()
        m = sheet.box([0.12] * 3, divisions=3)
        # The open box has one welded node at each panel junction.
        assert len(m.rest) == 4**3 - 2**3 - 2**2
        assert len(np.unique(m.rest.numpy(), axis=0)) == len(m.rest)
        np.testing.assert_allclose(
            m.data.tri_materials.numpy()[:, 3:],
            np.tile([sheet.longitudinal, sheet.transverse], (90, 1)) * sheet.thickness,
        )
        assert m.data.particle_mass.numpy().sum() == pytest.approx(
            5 * 0.12**2 * sheet.areal_density
        )
    else:
        m = RodMaterial().create_model(np.linspace([0, 0, 0], [0.2, 0, 0], 10))
    sim = Simulation(m, cfg=CFG)
    sim.enable_graph()
    sim.step()
    assert seed_crack(sim.topology, [0, 0, 3], [0, 0, 1]) is None
    mapping = seed_crack(sim.topology, [0.052, 0, 0], [1, 0, 0])
    assert sim.graph is not None
    w = sim.worlds[0]
    tri = w.model.data.tri_indices.numpy()
    left, right = (np.unique(tri[mapping.side == s]) for s in (-1, 1))
    assert not np.intersect1d(left, right).size
    np.testing.assert_allclose(
        w.model.data.particle_mass.numpy().sum(),
        m.data.particle_mass.numpy().sum(),
        rtol=1e-6,
    )
    q = w.positions()
    v = np.zeros_like(q)
    v[right, 0] = 0.06
    w.set_kinematics(q, v)
    for _ in range(10):
        sim.step()
    np.testing.assert_allclose(w.positions()[left], q[left], atol=5e-6)
    assert (w.positions() - q)[right, 0].mean() == pytest.approx(0.6 * sim.dt, abs=1e-5)


def test_tensile_fracture():
    sim = Simulation(solid(), cfg=CFG)
    assert sim.topology.fracture(0.05) is None
    w = sim.worlds[0]
    w.set_kinematics(Q * [1.2, 1, 1], np.zeros_like(Q))
    assert sim.topology.fracture(0.05) is not None
    assert len(sim.worlds[0].model.data.tet_indices) == 4


@pytest.mark.parametrize(
    "kind,gap",
    [("sand", None), ("elastic", None), ("notch", 0.0),
     ("snow", None), ("clay", None)],
)
def test_particle_cut(kind, gap):
    from enjade.model.particles import (
        MPMAlgo,
        MPMClay,
        MPMMaterial,
        MPMSand,
        MPMSettings,
        MPMSnow,
    )

    material = {
        "sand": MPMSand(),
        "snow": MPMSnow(),
        "clay": MPMClay(),
        "elastic": MPMMaterial(),
        "notch": MPMMaterial(),
    }[kind]
    pts = np.indices((4, 4, 4)).reshape(3, -1).T * 0.02 + 0.37
    m = MPMAlgo(
        pts,
        0.02**3,
        material=material,
        settings=MPMSettings(nodes=17, spacing=0.05, boundary=1, gravity=(0, 0, 0)),
    )
    kwargs = {}
    if kind in ("elastic", "notch"):
        import trimesh

        box = trimesh.creation.box(extents=[0.08] * 3)
        kwargs = {
            "mpm_surface_vertices": box.vertices + 0.4,
            "mpm_surface_triangles": box.faces,
        }
    model = Model.mesh([], mpm=m, **kwargs)
    sim = Simulation(model, cfg=CFG)
    sim.enable_graph()
    sim.step()
    center = [0.397, 0.371, 0.4] if kind == "notch" else [0.397, 0, 0]
    blade = {"radius": 0.029, "gap": gap} if kind == "notch" else {}
    r = seed_crack(sim.topology, center, [1, 0, 0], **blade)
    world = sim.worlds[0]
    new = world.model.mpm
    from solver_helpers import assert_affine_transfer

    assert_affine_transfer(m, new)
    for name in ("F", "mass", "v") + (("plastic_volume",) if m.is_plastic else ()):
        np.testing.assert_array_equal(
            getattr(new, name).numpy(), getattr(m, name).numpy()
        )
    np.testing.assert_allclose(new.x.numpy().mean(0), m.x.numpy().mean(0), atol=1e-6)
    assert (
        new.x.numpy()[r.side > 0, 0].min() - new.x.numpy()[r.side < 0, 0].max()
        > r.opening
    )
    assert new.particle_contacts and not new.skin_count
    assert new.fragment_count == (1 if kind == "notch" else 2)
    assert (new.ligament is not None) == (kind == "notch")
    np.testing.assert_array_equal(new.embedding_state.positions.numpy(), new.x.numpy())
    for _ in range(6):
        sim.step()
    new.check()


@pytest.mark.parametrize("driven", [False, True])
def test_partial_tear_leaves_a_connected_sheet(driven):
    mat, size = FiberMaterial(), [0.15, 0.15, 0.12]
    m = mat.box(size, divisions=10 if driven else 16)
    if driven:
        z = m.rest.numpy()[:, 2]
        m = mat.box(size, divisions=10, pinned_vertices=np.flatnonzero((z < .001) | (z > .119)),
                    plasticity=Plasticity(yield_angle=.14, fiber_yield=(.04, .04)))
    sim = Simulation(m, cfg=SimulationCfg(dt=.002, gravity=(0, 0, 0)) if driven else CFG)
    sim.enable_graph()
    if driven:
        for _ in range(20):
            sim.step()
    mapping = seed_crack(sim.topology, [0.075, 0, 0.12], [1, 0, 0], radius=.046 if driven else .04)
    w = sim.worlds[0]
    assert len(w.positions()) > len(m.rest)
    tri = w.model.data.tri_indices.numpy()
    assert np.intersect1d(tri[mapping.side > 0], tri[mapping.side < 0]).size
    np.testing.assert_allclose(
        m.data.particle_mass.numpy().sum(), 0.15**2 + 4 * 0.12 * 0.15, rtol=1e-6
    )
    x = w.positions()
    for step in range(80 if driven else 20):
        if driven:
            # Both copies of a cut rim point share the prescribed motion.
            target = x.copy()
            target[x[:, 2] > .119, 2] -= .038 * min(1, step / 58)
            w.set_targets(target)
        sim.step()
    assert np.isfinite(w.positions()).all()


def test_cut_tet_alongside_clay():
    from enjade.model.particles import MPMAlgo, MPMClay, MPMSettings

    m = MPMAlgo(
        [[0.34, 0.35, 0.34], [0.36, 0.35, 0.34]],
        0.02**3,
        velocities=[[0.01, 0, 0], [0.01, 0, 0]],
        material=MPMClay(density=1000),
        settings=MPMSettings(nodes=15, spacing=0.05, boundary=1, gravity=(0, 0, 0)),
    )
    q = np.array(
        [[0.25, 0.25, 0.2], [0.45, 0.25, 0.2], [0.25, 0.45, 0.2], [0.25, 0.25, 0.1]]
    )
    model = Model.mesh(q, tets=[[0, 2, 1, 3]], plasticity=Plasticity(yield_stress=500))
    model.add_mpm(m)
    sim = Simulation(model, cfg=CFG)
    sim.enable_graph()
    sim.step()
    w = sim.world
    load = np.zeros_like(w.positions())
    load[m.nodes : m.fem_offset, 0] = 1e-4
    w.set_forces(load)
    m.accumulated.fill_(0.23)
    m.plastic_volume.fill_(0.95)
    original = {
        k: getattr(w, k).numpy()[m.nodes : m.fem_offset]
        for k in ("position_data", "velocity", "target", "force")
    }
    seed_crack(sim.topology, [0.34, 0.25, 0.2], [1, 0, 0])
    new = sim.worlds[0].model.mpm
    assert new.fem_count > 4
    for key, expected in original.items():
        np.testing.assert_array_equal(
            getattr(sim.world, key).numpy()[new.nodes : new.fem_offset], expected
        )
    np.testing.assert_array_equal(new.x.numpy(), m.x.numpy())
    np.testing.assert_array_equal(new.F.numpy(), m.F.numpy())
    replicas = Simulation(sim.world.model, cfg=CFG, num_envs=2)
    replicas.reset([1])
    copy = replicas.worlds[1].model.mpm
    for key in ("F", "G", "plastic_volume", "accumulated"):
        np.testing.assert_array_equal(getattr(copy, key).numpy(), getattr(m, key).numpy())
    for _ in range(10):
        sim.step()
    new.check()


def test_unloaded_j2_residual_and_recut():
    def shear(law):
        m = Model.mesh(
            Q,
            tets=[[0, 1, 2, 3]],
            pinned=[0, 2, 3],
            solid=(1e5, 0.3, 0.01),
            plasticity=law,
        )
        sim = Simulation(m, cfg=SimulationCfg(dt=0.002, gravity=(0, 0, 0), sweeps=5))
        sim.enable_graph()
        w = sim.worlds[0]
        f = np.zeros_like(Q)
        f[1, 1] = 2.0
        for i in range(96):
            w.set_forces(f if i < 24 else f * 0)
            sim.step()
        return sim, w.positions()[1, 1]

    _, elastic = shear(None)
    sim, plastic = shear(Plasticity(yield_stress=1000, hardening=3000))
    assert abs(elastic) < 1.0e-6 and plastic > 0.02
    mass = sim.worlds[0].model.data.particle_mass.numpy().sum()
    assert seed_crack(sim.topology, [0.035, 0, 0], [1, 0, 0])
    sim.step()
    assert seed_crack(sim.topology, [0.07, 0, 0], [1, 0, 0])
    sim.step()
    w = sim.worlds[0]
    assert w.model.data.particle_mass.numpy().sum() == pytest.approx(mass)
    assert np.min(w.reference_snapshot()["equivalent_plastic_strain"]) > 0.1


def test_cut_keeps_loaded_uncut_features():
    from solver_helpers import box

    from enjade import ContactSettings

    # The first tet is cut. The second rests over a rigid face and all
    # body feature offsets change when the first tet gains vertices.
    block = Q * 0.18 + [-0.007, -0.009, 0.0207]
    points = np.vstack((block + [0.15, 0, 0], block))
    model = Model.mesh(
        points,
        tets=[[0, 1, 2, 3], [4, 5, 6, 7]],
        mass=0.01,
        solid=(1e5, 0.3, 0),
        bodies=[box("static", center=(0, 0, 0))],
        contact=ContactSettings(margin=0.002),
    )
    sim = Simulation(model, cfg=SimulationCfg(dt=0.002, gravity=(0, 0, -100)))
    sim.enable_graph()
    sim.step()
    old = sim.world
    before = old.contact_snapshot(forces_only=True)
    assert len(before["keys"]) and np.linalg.norm(before["lam"]) > 0
    mapping = seed_crack(sim.topology, [0.15, 0, 0], [1, 0, 0], gap=0.002)
    assert mapping and old.n < sim.world.n
    after = sim.world.contact_snapshot(forces_only=True)
    source = np.r_[mapping.ends[:, 0], np.arange(8, old.n)]
    actual = after["ids"]
    recovered = np.where(actual < 0, -1, source[actual])

    def order(ids):
        return np.lexsort(ids.T[::-1])

    left, right = order(before["ids"]), order(recovered)
    np.testing.assert_array_equal(recovered[right], before["ids"][left])
    for key in ("stiffness", "normals", "lam", "weights"):
        np.testing.assert_array_equal(after[key][right], before[key][left])
    sim.step()
    assert len(sim.world.contact_snapshot(forces_only=True)["keys"])


def test_cut_conserves_momentum_per_component():
    from enjade import ContactSettings

    # Two asymmetric, moving tets meet the same blade. One extra tet
    # misses it. Balancing a single world sum transfers both impulse
    # and spin between parts that have never touched each other.
    block = np.vstack((np.zeros(3), np.diag([0.08, 0.06, 0.04])))
    q = np.vstack(
        (block - [0.016, 0, 0], block + [-0.048, 0.22, 0], block + [0.20, 0.3, 0])
    )
    cells = np.arange(12).reshape(-1, 4)
    masses = np.array(
        [0.4, 0.3, 0.2, 0.1, 0.07, 0.08, 0.16, 0.12, 0.09, 0.1, 0.08, 0.12]
    )
    vel = np.random.default_rng(3249).normal(size=q.shape)
    model = Model.mesh(
        q,
        tets=cells,
        mass=masses,
        solid=(1e5, 0.3, 0),
        contact=ContactSettings(self_contact=False),
    )
    sim = Simulation(model, cfg=CFG)
    sim.world.set_kinematics(q, vel)
    result = seed_crack(sim.topology, [0, 0, 0], [1, 0, 0], gap=0.006)
    after = sim.world
    m = after.model.data.particle_mass.numpy()
    x, v = after.positions(), after.velocities()
    for piece, row in enumerate(cells):
        hit = result.ends[:, 0] // 4 == piece

        def measure(x, m, v):
            p = m[:, None] * v
            return np.r_[
                m.sum(), (m[:, None] * x).sum(0), p.sum(0), np.cross(x, p).sum(0)
            ]

        np.testing.assert_allclose(
            measure(x[hit], m[hit], v[hit]),
            measure(q[row], masses[row], vel[row]),
            atol=1e-7,
            rtol=2e-6,
        )
        if piece == 2:
            np.testing.assert_array_equal(x[hit], q[row].astype(np.float32))
            np.testing.assert_array_equal(v[hit], vel[row].astype(np.float32))


@pytest.mark.parametrize("paper", [False, True])
def test_failure_is_local_but_tool_can_cut_both(paper):
    q = Q[:3] if paper else Q
    vertices = np.vstack((q, q + [0, 0.16, 0]))
    count = len(q)
    cells = np.arange(2 * count).reshape(2, count)
    if paper:
        mesh = FiberMaterial().create_model(vertices, cells, direction=[1, 0, 0])
    else:
        mesh = Model.mesh(vertices, tets=cells)

    def strained():
        sim = Simulation(mesh, cfg=CFG)
        x = vertices.copy()
        x[:count, 0] *= 1.25
        sim.world.set_kinematics(x, np.zeros_like(x))
        sim.enable_graph()
        return sim

    sim = strained()
    top = sim.topology
    event = top.tear((0.1, 0.1), radius=np.inf) if paper else top.fracture(0.1)
    assert event is not None
    assert np.sum(event.parents == 1) == 1
    old = event.ends[:, 0] >= count
    np.testing.assert_array_equal(
        sim.world.positions()[old], vertices[count:].astype("f4")
    )
    sim.step()

    # A real infinite blade still intersects both components.
    event = seed_crack(Topology(strained()), [0.04, 0, 0], [1, 0, 0])
    assert np.all(np.bincount(event.parents) > 1)


@pytest.mark.parametrize("paper", [False, True])
def test_one_sided_clamp_keeps_pose_and_target(paper):
    from enjade import FiberMaterial

    if paper:
        mesh = FiberMaterial().create_model(
            Q[:3], [[0, 1, 2]], pinned_vertices=[0, 2], direction=[1, 0, 0]
        )
    else:
        mesh = Model.mesh(Q, tets=[[0, 1, 2, 3]], pinned=[0, 2, 3])
    sim = Simulation(mesh, cfg=CFG)
    sim.enable_graph()
    q = sim.world.positions()
    target = q + [0, 0, 0.0003]
    sim.world.set_targets(target)
    prior = sim.world.target.numpy()
    event = seed_crack(sim.topology, [0.04, 0, 0], [1, 0, 0], gap=0.004)
    w = sim.world
    pin = w.model.data.particle_flags.numpy() == 0
    np.testing.assert_array_equal(w.positions()[pin], q[event.ends[pin, 0]])
    np.testing.assert_array_equal(w.target.numpy()[pin], prior[event.ends[pin, 0]])
    delta = w.positions() - event.interpolate(q)
    elements = (w.model.data.tri_indices if paper else w.model.data.tet_indices).numpy()
    np.testing.assert_allclose(np.ptp(delta[elements], axis=1), 0, atol=5e-9)
    assert np.ptp(delta[:, 0]) == pytest.approx(0.004, abs=5e-9)
    sim.step()


def test_cut_between_opposing_clamps():
    from enjade import FiberMaterial

    q = np.array([[0, 0, 0], [0.1, 0, 0], [0, 0.1, 0], [0.1, 0.1, 0]])
    mesh = FiberMaterial().create_model(
        q, [[0, 1, 2], [1, 3, 2]], direction=[1, 0, 0], pinned_vertices=[0, 3]
    )
    sim = Simulation(mesh, cfg=CFG)
    sim.enable_graph()
    event = seed_crack(sim.topology, [0.04, 0, 0], [1, 0, 0], gap=0.003)
    pin = sim.world.model.data.particle_flags.numpy() == 0
    new = sim.world.positions()
    np.testing.assert_array_equal(new[pin], q[[0, 3]].astype("f4"))
    assert np.ptp(new[event.ends[:, 0] != event.ends[:, 1], 0]) == pytest.approx(0.003)
    sim.step()


@pytest.mark.parametrize("obstacle", ["rigid", "tet", "pinned section", "reverses"])
def test_rejected_opening_preserves_world(obstacle):
    from solver_helpers import box

    point, normal, gap, radius = [.04, 0, 0], [1, 0, 0], .23, np.inf
    error = "opening intersects"
    if obstacle == "rigid":
        mesh = Model.mesh(Q, tets=[[0, 1, 2, 3]], bodies=[box("static", center=(.14, .01, .01))])
    elif obstacle == "tet":
        neighbor = Q * .25 + [.13, .002, .002]
        mesh = Model.mesh(np.vstack((Q, neighbor)), tets=np.arange(8).reshape(2, 4))
    else:
        error = obstacle
        pins, gap = [0, 1], .003
        if obstacle == "reverses":
            pins, normal, gap, radius = [1, 2], [1, 1, 0], .2, .3
        mesh = Model.mesh(Q, tets=[[0, 1, 2, 3]], pinned=pins)
    sim = Simulation(mesh, cfg=CFG)
    sim.enable_graph()
    old, graph, q = sim.world, sim.graph, sim.world.positions()
    with pytest.raises(ValueError, match=error):
        seed_crack(sim.topology, point, normal, gap=gap, radius=radius)
    assert not sim.topology.events and sim.world is old and sim.graph is graph
    np.testing.assert_array_equal(sim.world.positions(), q)
    if obstacle in ("rigid", "tet"):
        assert seed_crack(sim.topology, point, normal, gap=.005)
    sim.step()


def test_face_clearance_for_coplanar_edges_and_moving_obstacles():
    from solver_helpers import opening_chord

    from enjade.model.opening import OpeningConflict

    tri = np.array([[0.0, 0, 0], [1.0, 0, 0], [0, 1.0, 0]])
    a = np.stack((tri, tri + [1, 0, 0]))
    # Coplanar parallel motion with overlapping AABBs, then a crossing
    # with no intersection at either endpoint.
    near = a + [0.6, 0.6, 0]
    b = np.stack((tri + [2, 0, 0], tri - [2, 0, 0]))
    opening_chord(np.vstack((a[0], near[0])), np.vstack((a[1], near[1])), .05)
    for other, skin in ((near, .075), (b, 1e-5)):
        with pytest.raises(OpeningConflict):
            opening_chord(np.vstack((a[0], other[0])), np.vstack((a[1], other[1])), skin)


@pytest.mark.parametrize("reverse", [False, True])
def test_folded_sheet_opening_preserves_return_flap(reverse):
    """A local oblique opening must not push a lip through the same sheet."""
    profile = [(-0.08, 0), (0, 0), (0.08, 0), (0.08, 0.005), (0.001, 0.005)]
    q = np.array([[x, y, z] for x, z in profile for y in (-0.01, 0.01)])
    tri = np.array(
        [
            row
            for a in range(0, 8, 2)
            for row in ((a, a + 2, a + 1), (a + 1, a + 2, a + 3))
        ]
    )
    mesh = FiberMaterial(thickness=0.0002).create_model(q, tri, direction=[0, 1, 0])
    sim = Simulation(mesh, cfg=CFG)
    sim.enable_graph()
    top = sim.topology
    old, graph = sim.world, sim.graph
    x = old.positions()
    normal = np.array([0.6, 0, 0.8]) * (-1 if reverse else 1)
    # Only the existing fold line at x=z=0 is in the blade disk. At
    # gap=20 mm the positive lip would travel 8 mm in z through the flap.
    with pytest.raises(ValueError, match="self-contact"):
        seed_crack(top, [0, 0, 0], normal, radius=0.012, gap=0.02)
    assert sim.world is old and sim.graph is graph and not top.events
    np.testing.assert_array_equal(old.positions(), x)
    assert seed_crack(top, [0, 0, 0], normal, radius=0.012, gap=0.003)
    sim.step()


@pytest.mark.parametrize("paper", [True, False])
@pytest.mark.parametrize("second_loaded", [True, False])
def test_automatic_failure_requires_feasible_gap(paper, second_loaded):
    from solver_helpers import box

    # Both samples can fail. The more heavily loaded one would hit the box.
    block = Q[:3] if paper else Q
    q = np.vstack((block, block + [0, 0.2, 0]))
    cells = np.arange(len(q)).reshape(2, -1)
    body = box("static", center=[0.15, 0.01, 0.01])
    if paper:
        mesh = FiberMaterial().create_model(q, cells, direction=[1, 0, 0])
    else:
        mesh = Model.mesh(q, tets=cells)
    sim = Simulation(mesh.with_bodies([body]), cfg=CFG)
    sim.enable_graph()
    x = sim.world.positions()
    x[: len(block), 0] *= 1.25
    if second_loaded:
        x[len(block) : len(q), 0] *= 1.18
    sim.world.set_kinematics(x, np.zeros_like(x))
    top = sim.topology
    old, graph = sim.world, sim.graph
    gap = 0.018
    hit = (
        top.tear((0.1, 0.1), radius=np.inf, gap=gap)
        if paper
        else top.fracture(0.1, gap=gap)
    )
    if second_loaded:
        assert len(top.events) == 1 and np.sum(hit.parents == 0) == 1
        children = hit.ends[:, 0] >= len(block)
        new = sim.world.positions()[: len(children)]
        np.testing.assert_array_equal(new[~children], x[: len(block)])
        assert np.ptp((new - hit.interpolate(x))[children, 0]) == pytest.approx(gap)
    else:
        assert (
            hit is None and not top.events and sim.world is old and sim.graph is graph
        )
        np.testing.assert_array_equal(old.positions(), x)
    sim.step()


@pytest.mark.parametrize("crossing", [True, False])
def test_opening_edge_crossing_without_vertex_hit(crossing):
    from solver_helpers import opening_chord

    from enjade.model.opening import OpeningConflict

    # Two narrow strips overlap only at their interiors in xy. All six
    # vertices stay outside the opposite triangle throughout the sweep.
    x = np.array(
        [
            [-1, 0, 0],
            [1, 0, 0],
            [1, 0.1, 0],
            [0, -1, -1],
            [0, 1, -1],
            [0.1, 1, -1],
        ],
        float,
    )
    y = x.copy()
    y[3:, 2] = 1 if crossing else -0.1
    if crossing:
        with pytest.raises(OpeningConflict, match="self-contact"):
            opening_chord(x, y, 1e-5)
    else:
        opening_chord(x, y, 1e-5)


def test_opening_uses_actual_snapped_edge_direction():
    from solver_helpers import opening_chord

    edge = np.array([[0., 0, 0], [.01, .05, 0]])
    x = np.vstack((edge, [.05, 0, 0], edge[::-1], [-.05, 0, 0]))
    y = x.copy()
    y[:3, 0] += .002
    opening_chord(x, y, .0005, gap=.002)


@pytest.mark.parametrize("paper", [False, True])
@pytest.mark.parametrize("through_vertex", [False, True])
def test_cut_transfers_point_loads_by_virtual_work(paper, through_vertex):
    """A blade can duplicate a loaded node but must not spread a point force."""
    from enjade import ContactSettings, FiberMaterial

    contact = ContactSettings(self_contact=False)

    q = Q[:3] if paper else Q
    if paper:
        mesh = FiberMaterial().create_model(
            q, [[0, 1, 2]], direction=[1, 0, 0], contact=contact
        )
    else:
        mesh = Model.mesh(
            q, tets=[[0, 1, 2, 3]], mass=[0.1, 0.3, 0.2, 0.1], contact=contact
        )
    sim = Simulation(mesh, cfg=CFG)
    sim.enable_graph()
    force = np.zeros_like(q, dtype=np.float32)
    force[0] = [0.02, 0.03, -0.01]
    force[1] = [-0.015, 0.03, 0]
    sim.world.set_forces(force)
    point = [0, 0, 0] if through_vertex else [0.04, 0, 0]
    mapping = seed_crack(sim.topology, point, [1, -0.5, 0], gap=0)
    assert mapping is not None
    load = sim.world.force.numpy()
    x = sim.world.positions()
    np.testing.assert_allclose(load.sum(0), force.sum(0), atol=1e-8)
    np.testing.assert_allclose(
        np.cross(x, load).sum(0), np.cross(q, force).sum(0), atol=1e-9
    )
    # Pull back via the transpose of the kinematic interpolation. This
    # checks work against every parent nodal variation, including flexure.
    virtual = mapping.interpolate(np.eye(len(q)))
    np.testing.assert_allclose(virtual.T @ load, force, atol=1e-8)
    a, b = mapping.ends.T
    assert np.any(a != b)
    np.testing.assert_array_equal(load[a != b], 0)
    copies = (a == 0) & (a == b)
    assert copies.sum() == 1 + through_vertex
    mass = sim.world.model.data.particle_mass.numpy()[copies]
    expected = mass[:, None] * force[0] / mass.sum()
    np.testing.assert_allclose(load[copies], expected, atol=1e-8)
    sim.step()


def test_recut_keeps_sheet_metric_under_plastic_stretch():
    """Reset geometry is deformed. Material area and lengths stay in the original sheet."""
    from enjade import ContactSettings, FiberMaterial

    q = np.array([[0, 0, 0], [0.1, 0, 0], [0.1, 0.1, 0], [0, 0.1, 0]])
    model = FiberMaterial().create_model(
        q,
        [[0, 1, 2], [0, 2, 3]],
        direction=[1, 0, 0],
        contact=ContactSettings(self_contact=False),
        pinned_vertices=range(4),
        plasticity=Plasticity(fiber_yield=(0.02, 0.02)),
    )
    sim = Simulation(model, cfg=CFG)
    sim.enable_graph()
    sim.world.set_targets(q * [1.2, 1, 1])
    sim.step()
    reference = sim.world.reference_snapshot()["tri_poses"]
    assert not np.allclose(reference, model.data.tri_poses.numpy())
    for point, normal in (([0.043, 0, 0], [1, 0, 0]), ([0, 0.053, 0], [0, 1, 0])):
        x = sim.world.positions()[sim.world.model.data.tri_indices.numpy()]
        elastic = (x[:, 1:] - x[:, :1]).transpose(0, 2, 1) @ reference
        mapping = seed_crack(sim.topology, point, normal, gap=0)
        assert mapping is not None
        q = mapping.interpolate(q)
        data = sim.world.model.data
        tri = data.tri_indices.numpy()
        x = sim.world.positions()[tri]
        reference = sim.world.reference_snapshot()["tri_poses"]
        np.testing.assert_allclose(
            (x[:, 1:] - x[:, :1]).transpose(0, 2, 1) @ reference,
            elastic[mapping.parents],
            atol=3e-6,
        )
        a, b, c = q[tri].transpose(1, 0, 2)
        area = np.linalg.norm(np.cross(b - a, c - a), axis=1) / 2
        np.testing.assert_allclose(data.tri_areas.numpy(), area, rtol=2e-6)
        a, b = q[data.edge_indices.numpy()[:, 2:]].transpose(1, 0, 2)
        np.testing.assert_allclose(
            data.edge_rest_length.numpy(), np.linalg.norm(b - a, axis=1), rtol=2e-6
        )
    sim.reset()
    sim.step()
    np.testing.assert_allclose(
        sim.world.model.data.tri_areas.numpy().sum(), 0.01, rtol=2e-6
    )


@pytest.mark.parametrize("scored", [False, True])
def test_cut_new_hinges_use_parent_plate_rigidity(scored):
    """A diagonal inside one panel must not inherit a neighboring score."""
    from enjade import ContactSettings, FiberMaterial

    material = FiberMaterial()
    q = np.array([[0, 0, 0], [0.1, 0, 0], [0, 0.1, 0], [0.1, 0.1, 0]])
    faces = [[0, 1, 2], [1, 3, 2]] if scored else [[0, 1, 2]]
    model = material.create_model(
        q[: len(faces) + 2],
        faces,
        direction=[1, 0, 0],
        scores=[(1, 2, 0.1)] if scored else (),
        contact=ContactSettings(self_contact=False),
    )
    sim = Simulation(model, cfg=CFG)
    mapping = seed_crack(sim.topology, [0.04, 0, 0], [1, 0, 0], gap=0)
    assert mapping is not None
    data = sim.world.model.data
    tri = data.tri_indices.numpy()
    area = data.tri_areas.numpy()
    edges = data.edge_indices.numpy()
    length = data.edge_rest_length.numpy()
    rigidity = sim.world.reference_snapshot()["edge_bending_properties"][:, 0]
    live = np.flatnonzero(edges[:, 1] >= 0)
    assert len(live) > 0
    for i in live:
        u, v = edges[i, 2:]
        parents = np.unique(mapping.ends[[u, v]])
        factor = 0.1 if set(parents) == {1, 2} else 1.0
        incident = (tri == u).any(1) & (tri == v).any(1)
        expected = material.bending_rigidity * factor * length[i] / area[incident].sum()
        assert rigidity[i] == pytest.approx(expected, rel=2e-6)


def test_recut_keeps_tet_mass_on_material_volume(tmp_path):
    """A nonuniform deformation must not change relative mass lumps on a later cut."""
    from enjade import ContactSettings

    q = np.vstack([Q, [0, 0, -0.1]])
    cells = np.array([[0, 1, 2, 3], [0, 2, 1, 4]])
    model = Model.mesh(
        q,
        tets=cells,
        mass=np.bincount(cells.ravel()) * 0.001,
        pinned=range(len(q)),
        contact=ContactSettings(self_contact=False),
        plasticity=Plasticity(yield_stress=1000, hardening=100),
    )
    sim = Simulation(model, cfg=CFG)
    x = q.copy()
    x[3, 2] *= 1.3
    x[4, 2] *= 0.8
    sim.world.set_targets(x)
    sim.step()
    for axis, location in enumerate((0.034, 0.022)):
        if axis:
            snapshot = tmp_path / "split.npz"
            sim.world.model.save(snapshot)
            sim = Simulation(Model.load(snapshot), cfg=CFG)
            np.testing.assert_allclose(sim.world.positions(), x, atol=1e-7)
        old = sim.world.reference_snapshot()["equivalent_plastic_strain"]
        mapping = seed_crack(sim.topology, [location] * 3, np.eye(3)[axis], gap=0)
        assert mapping is not None
        q = mapping.interpolate(q)
        x = mapping.interpolate(x)
        data = sim.world.model.data
        np.testing.assert_array_equal(
            sim.world.reference_snapshot()["equivalent_plastic_strain"],
            old[mapping.parents],
        )
        cells = data.tet_indices.numpy()
        material = q[cells]
        fractions = np.linalg.det(material[:, 1:] - material[:, :1]) / 0.001
        mass = np.bincount(cells.ravel(), weights=np.repeat(fractions * 0.001, 4))
        np.testing.assert_allclose(data.particle_mass.numpy(), mass, rtol=1e-5)


def test_opened_skin_preserves_spin_and_child_velocity():
    import trimesh

    from enjade.model.particles import MPMAlgo, MPMSettings

    q = (np.indices((4, 4, 4)).reshape(3, -1).T - 1.5) * 0.02 + 0.4
    v = np.cross([1.3, -0.2, 2], q - 0.4) + [0.3, 0.2, 0.1]
    m = MPMAlgo(
        q,
        0.02**3,
        v,
        settings=MPMSettings(nodes=17, spacing=0.05, boundary=1, gravity=(0, 0, 0)),
    )
    box = trimesh.creation.box(extents=[0.08] * 3)
    sim = Simulation(
        Model.mesh(
            [],
            mpm=m,
            mpm_surface_vertices=box.vertices + 0.4,
            mpm_surface_triangles=box.faces,
        ),
        cfg=SimulationCfg(dt=m.settings.dt, gravity=m.settings.gravity),
    )
    x, u = m.x.numpy().astype(float), m.v.numpy().astype(float)
    event = seed_crack(sim.topology, [0.385, 0, 0], [1, 0, 0], gap=0.008)
    new = sim.world.model.mpm
    y, w = new.x.numpy().astype(float), new.v.numpy().astype(float)
    for side in (-1, 1):
        mask = event.side == side
        np.testing.assert_allclose((w[mask] - u[mask]).mean(0), 0, atol=3e-8)

    def moment(a, b):
        return np.cross(a - a.mean(0), b).mean(0)

    np.testing.assert_allclose(moment(y, w), moment(x, u), atol=2e-9)
    sim.step()
    new.check()


@pytest.mark.parametrize("kind", ["rod", "sheet", "fiber", "tet"])
@pytest.mark.parametrize("uneven", [False, True])
def test_opposing_clamps_spread_cut_strain(kind, uneven):
    """A straight prismatic specimen has a linear extension on either side."""
    from itertools import permutations

    from enjade import CosseratMaterial, ShellMaterial

    dx, gap = 0.02, 0.004
    axis = np.linspace(0, 12 * dx, 13)
    if uneven:
        axis = axis * (0.5 + axis / (2 * axis[-1]))
    if kind == "rod":
        r = CosseratMaterial().create_rod(
            np.column_stack((axis, np.zeros((13, 2)))), pinned=[0, 12]
        )
        a, b = r._split(5, 1.0, gap=gap)
        y = np.concatenate([a.x[:, 0], b.x[:, 0]])
        orig = np.r_[axis[:7], axis[6:]]
        mass = np.r_[a.mass, b.mass]
        assert a.energy() + b.energy() == pytest.approx(r.energy(), abs=1e-15)
    else:
        shape = (13, 3, 2) if kind == "tet" else (13, 3)
        q = np.indices(shape).reshape(len(shape), -1).T * dx
        if kind != "tet":
            q = np.column_stack((q, np.zeros(len(q))))
        q[:, 0] = axis[np.rint(q[:, 0] / dx).astype(int)]
        ids = np.arange(len(q)).reshape(shape)
        cells = []
        for corner in np.ndindex(*(np.array(shape) - 1)):
            for order in permutations(range(len(shape))):
                step = np.eye(len(shape), dtype=int)[list(order)].cumsum(0)
                cell = ids[
                    tuple((corner + np.vstack((np.zeros(len(shape), int), step))).T)
                ]
                edges = (q[cell[1:]] - q[cell[0]])[:, : len(shape)]
                if np.linalg.det(edges) < 0:
                    cell[[1, 2]] = cell[[2, 1]]
                cells.append(cell)
        pin = np.flatnonzero((q[:, 0] == 0) | (q[:, 0] == axis[-1]))
        if kind == "tet":
            model = Model.mesh(q, tets=cells, mass=0.001, pinned=pin)
        else:
            mat = FiberMaterial() if kind == "fiber" else ShellMaterial()
            kw = {"direction": [1, 0, 0]} if kind == "fiber" else {}
            model = mat.create_model(q, cells, pinned_vertices=pin, **kw)
        s = Simulation(model, cfg=CFG)
        old = s.world.positions()
        event = seed_crack(Topology(s), [axis[6], 0, 0], [1, 0, 0], gap=gap)
        orig = event.interpolate(old)[:, 0]
        y = s.world.positions()[:, 0]
        mass = s.world.model.data.particle_mass.numpy()
        s.step()
    delta = y - orig
    assert abs(np.average(delta, weights=mass)) < 2e-8
    profile = np.minimum(orig / axis[6], (axis[-1] - orig) / (axis[-1] - axis[6]))
    for side in (-1, 1):
        bank = side * (y - axis[6]) > 0
        amplitude = np.max(side * delta[bank])
        assert amplitude > 0
        np.testing.assert_allclose(
            delta[bank], side * amplitude * profile[bank], atol=4e-8
        )
    assert np.ptp(delta) == pytest.approx(gap, abs=4e-8)


def test_cut_component_labels_use_local_vertices():
    from enjade.model.fem_cut import _connectivity

    # Material indices can follow a large grid prefix and appear in any order.
    cells = np.array([[1000005, 1000008, 1000009],
                      [1000002, 1000001, 1000000],
                      [1000007, 1000009, 1000008],
                      [1000003, 1000002, 1000000]])
    vertices, roots = _connectivity(cells)
    np.testing.assert_array_equal(
        vertices,
        [1000000, 1000001, 1000002, 1000003, 1000005, 1000007, 1000008, 1000009],
    )
    np.testing.assert_array_equal(roots, [0, 0, 0, 0, 4, 4, 4, 4])


def test_crushed_carton_tear():
    mat, size = FiberMaterial(), [0.15, 0.15, 0.12]
    z = mat.box(size, divisions=10).rest.numpy()[:, 2]
    m = mat.box(
        size,
        divisions=10,
        pinned_vertices=np.flatnonzero((z < 0.001) | (z > 0.119)),
        plasticity=Plasticity(yield_angle=0.14, fiber_yield=(0.002, 0.002)),
    )
    sim = Simulation(m, cfg=SimulationCfg(dt=0.002, gravity=(0, 0, 0)))
    w = sim.world
    initial = w.reference_snapshot()
    q = w.positions()
    for step in range(59):
        x = q.copy()
        x[z > 0.119, 2] -= 0.034 * step / 58
        w.set_targets(x)
        sim.step()
    before = w.reference_snapshot()
    assert np.max(abs(before["edge_rest_angle"] - initial["edge_rest_angle"])) > 0.1
    assert np.max(abs(before["tri_poses"] - initial["tri_poses"])) > 0.01
    e = sim.topology.tear((0.001, 0.001))
    assert e
    after = sim.world.reference_snapshot()

    def angles(model, history, source):
        return {
            tuple(sorted(source[row[2:]])): v
            for row, v in zip(
                model.data.edge_indices.numpy(), history["edge_rest_angle"]
            )
            if row[1] >= 0 and min(source[row[2:]]) >= 0
        }

    a = angles(m, before, np.arange(len(q)))
    b = angles(
        sim.world.model, after, np.where(e.ends[:, 0] == e.ends[:, 1], e.ends[:, 0], -1)
    )
    ids = list(a.keys() & b.keys())
    assert len(ids) > len(a) * 0.9
    np.testing.assert_allclose([b[k] for k in ids], [a[k] for k in ids], atol=1e-7)
    parents = np.flatnonzero(np.bincount(e.parents) == 1)
    children = np.flatnonzero(np.isin(e.parents, parents))
    assert len(children) > 0 and len(e.parents) > len(before["tri_poses"])
    np.testing.assert_allclose(
        after["tri_poses"][children],
        before["tri_poses"][e.parents[children]],
        atol=1e-4,
    )
    for _ in range(10):
        sim.step()


@pytest.mark.parametrize(
    "paper,axis,speed",
    [
        (True, None, -0.2),
        (True, None, 0.2),
        (False, None, -0.2),
        (False, None, 0.2),
        (False, 0, -0.1),
        (False, 1, -0.1),
    ],
)
def test_new_lips_unilateral(paper, axis, speed):
    """Independent SAT oracle after each accepted step, including recuts."""
    from itertools import combinations

    mesh = (
        FiberMaterial().create_model(Q[:3], [[0, 1, 2]], direction=[1, 0, 0])
        if paper
        else Model.mesh(Q, tets=[[0, 1, 2, 3]])
    )
    sim = Simulation(mesh, cfg=CFG)
    sim.enable_graph()
    label = np.zeros(1, int)
    cuts = (
        [(0, 0.04)]
        if axis is None
        else [(0, 0.038), (axis, 0.063 if axis == 0 else 0.027)]
    )
    for j, (d, level) in enumerate(cuts):
        before = sim.world.positions()
        direction = np.eye(3)[d]
        event = seed_crack(sim.topology, direction * level, direction, gap=0.0)
        w = sim.world
        delta = w.positions() - event.interpolate(before)
        width = w.model.data.collision_thickness.numpy().max()
        clearance = w.model.contact.radius + 2 * width
        # Different parents balance their own first moments.
        _, row, counts = np.unique(event.ends, axis=0, return_index=True, return_counts=True)
        first = row[counts == 2]
        assert len(first) > 0
        np.testing.assert_array_equal(event.ends[first], event.ends[first + 1])
        gaps = np.abs(delta[first, d] - delta[first + 1, d])
        assert np.all((gaps >= clearance) & (gaps <= clearance + 5e-6))
        np.testing.assert_allclose(delta[:, np.arange(3) != d], 0, atol=1e-8)
        label = 2 * label[event.parents] + (event.side > 0)
        cells = (
            w.model.data.tri_indices if paper else w.model.data.tet_indices
        ).numpy()
        assert len(np.unique(label)) == (2 if j == 0 else 3 + d)
        velocity = np.zeros_like(w.positions())
        for k in np.unique(label):
            ix = np.unique(cells[label == k])
            velocity[ix, d] = speed if k % 2 else -speed
            if j and d:
                velocity[ix, 0] = speed if k >= 2 else -speed
        w.velocity.copy_(velocity)
        a, b = np.where(np.triu(label[:, None] != label[None, :]))
        for _ in range(6):
            sim.step()
            x = w.positions().astype(float)[cells]
            edges = np.stack(
                [x[:, j] - x[:, i] for i, j in combinations(range(cells.shape[1]), 2)],
                1,
            )
            if paper:
                n = np.cross(
                    np.concatenate((edges[a], edges[b]), axis=1), [0.0, 0.0, 1.0]
                )
            else:
                assert np.linalg.det(x[:, 1:] - x[:, :1]).min() > 0
                normals = np.stack(
                    [
                        np.cross(x[:, j] - x[:, i], x[:, k] - x[:, i])
                        for i, j, k in combinations(range(4), 3)
                    ],
                    1,
                )
                n = np.concatenate(
                    (
                        normals[a],
                        normals[b],
                        np.cross(edges[a, :, None], edges[b, None]).reshape(
                            len(a), 36, 3
                        ),
                    ),
                    1,
                )
            lengths = np.linalg.norm(n, axis=2)
            n /= np.maximum(lengths[:, :, None], 1e-30)
            u, v = x[a] @ n.transpose(0, 2, 1), x[b] @ n.transpose(0, 2, 1)
            gap = np.maximum(u.min(1) - v.max(1), v.min(1) - u.max(1))
            clearance = np.where(lengths > 1e-12, gap, -np.inf).max(1)
            assert clearance.min() >= -1e-6
            assert np.linalg.norm(w.velocities(), axis=1).max() < 1.0
        if speed > 0:
            assert x[label == 1, :, 0].min() - x[label == 0, :, 0].max() > 1e-4


def test_rigid_work_is_zero():
    from enjade.model.damage import _deformation

    rotation = np.roll(np.eye(3), 1, axis=0)
    displacement, frame = _deformation(Q, Q @ rotation + [0.2, -0.4, 0.3])
    np.testing.assert_allclose(displacement, 0, atol=1e-15)
    np.testing.assert_allclose(frame, rotation, atol=1e-14)


@pytest.mark.parametrize("axis", range(3))
def test_material_opening_rotates_with_stress(axis):
    from enjade.model.damage import _facet_direction, _principal, _stress

    x = np.vstack((np.zeros(3), np.eye(3), -np.eye(3)))
    cells = np.array([[0, 1, 2, 3], [0, 4, 3, 2], [0, 1, 3, 5], [0, 1, 6, 2]])
    work = np.ones(len(cells))
    props = np.ones((len(cells), 2))
    R = np.eye(3) - 2 * np.outer([1, 2, 3], [1, 2, 3]) / 14
    R[:, 0] *= -1
    for rotation in (np.eye(3), R):
        for stretch in (0.9 * np.eye(3), np.eye(3) + 0.2 * np.diag(np.eye(3)[axis])):
            F = rotation @ stretch
            tau = _stress(np.broadcast_to(F, (len(cells), 3, 3)), props)
            for n in (_principal(tau), _facet_direction(x @ F.T, cells, tau, work)):
                if stretch[axis, axis] < 1:
                    assert n is None
                else:
                    assert abs(n @ rotation[:, axis]) == pytest.approx(1)


def test_shell_opening_follows_fibre_stress():
    from enjade.model.damage import _principal, _stress

    F = 1.1 * np.eye(3)[None, :, :2]
    for axis, fibres in enumerate(((10, 5), (5, 10))):
        tau = _stress(F, np.array([[1, 1, 0, *fibres]]))
        assert abs(_principal(tau)[axis]) == pytest.approx(1)


def test_local_tet_fracture_opens_shared_face_without_subdivision():
    from enjade.model.cut_geometry import split

    points = np.vstack((np.zeros(3), np.eye(3), [0, 0, -1]))
    cells = np.array([[0, 1, 2, 3], [0, 2, 1, 4]])
    # A second, unloaded contact patch lies in the same fracture plane.
    points = np.vstack((points, points + [3, 0, 0]))
    cells = np.vstack((cells, cells + 5))
    mapping, result, _basis, lip = split(
        points, cells, np.array([0, 0, 0.1]), np.array([0, 0, 1]), 5., 0,
        component=np.arange(len(points)) == 0,
    )
    assert not np.intersect1d(*result[:2]).size
    assert np.intersect1d(*result[2:]).size == 3
    np.testing.assert_array_equal(mapping.interpolate(points)[result], points[cells])
    np.testing.assert_array_equal(mapping.parents, np.arange(len(cells)))
    assert np.count_nonzero(lip) == 6


@pytest.mark.parametrize(
    "stretch,advance", [(0.9, False), (1.0, False), (1.004, False), (1.12, True)]
)
@pytest.mark.parametrize("history", [False, True])
def test_tet_front_without_tool(stretch, advance, history):
    """A pre-existing notch can run under internal tension after contact ends."""
    x = np.vstack((Q, [0, 0, -0.1]))
    model = Model.mesh(
        x,
        tets=[[0, 1, 2, 3], [0, 2, 1, 4]],
        mass=1.0,
        solid=(1.0e5, 0.3, 0),
        plasticity=Plasticity(yield_stress=5000, hardening=1000) if history else None,
    )
    if history:
        model.initial_plastic_strain = np.full(2, 0.2, dtype=np.float32)
    sim = Simulation(model, cfg=CFG)
    state = sim.topology.enable_fracture("fem", fracture_energy=1.0)
    seed_crack(sim.topology, [0, 0, 0], [0, 0, 1], radius=0.05)
    before = sim.world.model.data.tet_indices.numpy()
    assert len(np.intersect1d(*before)) == 2
    q = sim.world.positions() * [1, 1, stretch]
    sim.world.set_kinematics(q, np.zeros_like(q))
    sim.step()
    after = sim.world.model.data.tet_indices.numpy()
    assert state.work == 0
    assert len(np.intersect1d(*after)) == (0 if advance else 2)
    assert (state.spent > 0) == advance


def test_independent_tet_fronts():
    """Advancing the loaded notch leaves the unloaded one welded."""
    x = np.vstack((Q, [0, 0, -0.1]))
    cells = np.array([[0, 1, 2, 3], [0, 2, 1, 4]])
    model = Model.mesh(
        np.vstack((x, x + [0.3, 0, 0])),
        tets=np.vstack((cells, cells + 5)),
        mass=1.0,
        solid=(1.0e5, 0.3, 0),
    )
    sim = Simulation(model, cfg=CFG)
    sim.topology.enable_fracture("fem", fracture_energy=1.0)
    for offset in (0.0, 0.3):
        seed_crack(sim.topology, [offset, 0, 0], [0, 0, 1], radius=0.05)
    for i in range(2):
        q = sim.world.positions()
        q[(q[:, 0] > 0.2) == i, 2] *= 1.12
        sim.world.set_kinematics(q, np.zeros_like(q))
        sim.step()
        t = sim.world.model.data.tet_indices.numpy()
        assert not np.intersect1d(*t[:2]).size
        assert np.intersect1d(*t[2:]).size == (2 if i == 0 else 0)


@pytest.mark.parametrize("skin", [False, True])
def test_mpm_contact_front(skin, monkeypatch):
    """Real contact, mixed sample order and an unloaded body sharing the field."""
    pytest.importorskip("trimesh")
    from contact_cut import mpm_block, wedge
    from stflip_suite import shell

    from enjade import MPMCfg, PlaneCfg, SceneCfg, TriangleMeshCfg

    center = np.array([0.18, 0.18, 0.14])
    block = mpm_block("clay", center, 0.001, skin)
    origin = np.array([0.063, 0.168, 0.116])
    x = origin + (np.indices((4, 4, 4)).reshape(3, -1).T + 0.5) * 0.006
    vertices, faces = shell(np.full(3, 0.024), origin, 1, closed=True)
    other = MPMCfg(
        positions=x,
        rest_volumes=block.rest_volumes,
        material=block.material,
        surface=None if skin else TriangleMeshCfg(vertices=vertices, faces=faces),
    )
    start = center + [0, 0, 0.024 + 0.049 + 0.006]
    tool = wedge(np.array([0.006, 0.17, 0.098]), start, 0, False)
    scene = SceneCfg(
        mpm={"other": other, "target": block},
        planes={"floor": PlaneCfg(offset=0.115)},
        obstacles=(tool,),
    )
    sim = Simulation(scene, cfg=SimulationCfg(dt=0.001, sweeps=6))
    sim.enable_graph()
    state = sim.topology.enable_fracture("mpm", fracture_energy=1.0)
    original = sim.world
    graph = sim.graph
    tensor = type(original.mpm.x)
    read = tensor.numpy

    def checked(value, *args, **kwargs):
        # The synchronous simulation reports solver status once per step.
        assert value is sim._status, "MPM fracture read back simulation data"
        return read(value, *args, **kwargs)

    first = None
    for i in range(80):
        sim.world.set_body_target("blade", start - [0, 0, i * 0.0005], [1, 0, 0, 0])
        with monkeypatch.context() as guard:
            guard.setattr(tensor, "numpy", checked)
            sim.step()
        assert sim.world is original and sim.graph is graph
        m = sim.world.mpm
        if i < 8:
            assert state.work == state.spent == 0
        if first is None and m.ligament is not None:
            assert m.fragment_count == 1 and state.work >= state.spent > 0
            from enjade.common.fields import Field
            layout = sim.world.integers.numpy()
            start_mask = layout[Field.collision_vertex_mask] + m.nodes
            mask = layout[start_mask:start_mask + m.surface] > 0
            assert np.all(mask[len(x):len(m.x)] == 1)
            assert np.all(mask[:len(x)] == int(skin))
            assert np.all(mask[len(m.x):] == int(not skin))
            assert sim.topology.events
            at_break, onset = state.work, i
            first = m.ligament.edges.copy()
            graph = sim.graph
        elif first is not None and m.ligament is not None and len(m.ligament.edges) < len(first):
            assert sim.graph is graph
            assert set(map(tuple, m.ligament.edges)) < set(map(tuple, first))
            assert m.ligament.edges.min() >= len(x)
            assert np.unique(m.labels.numpy()[:len(x)]).size == 1
            assert not state.energy[:len(x)].any()
            m.check()
            if i >= onset + 8 and state.work > at_break:
                c = sim.world.contact_snapshot(forces_only=True)
                ids = c["ids"][c["weights"] != 0] - m.nodes
                assert np.any((ids >= len(x)) & (ids < len(m.x)))
                assert mask[ids[(ids >= 0) & (ids < len(mask))]].all()
                break
    else:
        pytest.fail("No continued contact work and local crack growth after initiation")
    # Selected episode resets use the same GPU table as captured runs.
    sim.reset([0])
    assert state.link_count == state.retired_proxies == state.work == state.spent == 0
    assert not state.energy.any()
    active = sim.world.integers.numpy()[start_mask:start_mask + m.surface] > 0
    assert np.all(active[:len(x)] == int(skin))
    assert np.all(active[len(x):len(m.x)] == int(not skin))
    assert active[len(m.x):].all()
    sim.reset()
    run = sim.capture_run()
    assert run.launch(3).result()["error"] == 0
    assert state.link_count == state.work == 0


@pytest.mark.parametrize("skin,through", [(False, False), (True, True)])
def test_mpm_intersecting_fronts(skin, through):
    """Intersect a partial or complete cut with a transverse second pass."""
    pytest.importorskip("trimesh")
    from contact_cut import mpm_block, wedge
    from enjade import PlaneCfg, SceneCfg

    center = np.array([.18, .18, .14])
    start = center + [0, 0, .108]
    scene = SceneCfg(
        mpm={"block": mpm_block("clay", center, .001, skin)},
        planes={"floor": PlaneCfg(offset=.115)},
        obstacles=(wedge(np.array([.006, .17, .098]), start, 0, False),),
    )
    sim = Simulation(scene, cfg=SimulationCfg(dt=.001, sweeps=6))
    state = sim.topology.enable_fracture("mpm", fracture_energy=1.)
    sim.enable_graph()
    graph, m = sim.graph, sim.world.mpm
    for i in range(810):
        t = i if i < 400 else i-410
        phase = np.clip(t/256 if t <= 276 else (386-t)/110, 0, 1)
        stroke = .0825 if through or i >= 400 else .059
        turn = np.clip((i-390)/18, 0, 1)
        angle = np.pi/4 * turn
        target = start + [.078*turn, 0, -stroke*(1-np.cos(np.pi*phase))/2]
        sim.world.set_body_target("blade", target, [np.cos(angle), 0, 0, np.sin(angle)])
        sim.step()
        if i == 389:
            assert len(np.unique(m.labels.numpy())) == 2 and m.fragment_count == 1 + through
            broken = state.rest.numpy() < 0
            assert broken.any()
    assert sim.graph is graph and state.retired_proxies == int(skin)
    assert m.fragment_count == (3 if through else 1)
    assert (state.link_count == 0) == through
    assert state.work * (1 - 1e-4) <= state.spent + state.energy.sum()
    assert state.remaining_fields == 0
    # Three banks meet: both arms of the first fracture and the new branch.
    labels = m.labels.numpy()
    assert np.all((state.rest.numpy() < 0)[broken])
    pairs = state.reference[5].numpy()[state.rest.numpy() < 0]
    banks = np.unique(np.sort(labels[pairs], axis=1), axis=0)
    np.testing.assert_array_equal(banks, [[0, 1], [0, 2], [1, 2]])
