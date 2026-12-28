"""Signed solid increments, repaired histories and local contact acceptance."""

import numpy as np
import pytest
from scipy.spatial.transform import Rotation
from solver_helpers import seed_crack

from enjade.model.particles import MPMAlgo, MPMSand, MPMSettings


def test_inverted_cell_stress_and_psd(mpm_scenes):
    m, s = mpm_scenes.block(False, side=8)
    a = s._solvers[0].assembly
    # Mix two histories so that sum(V J^2) cannot be replaced with mean(J)^2.
    history = m.F.numpy().reshape(-1, 3, 3)
    history[::2, 0, 0] = 0.8
    history[::2, 1, 0] = 0.13
    m.F.copy_(history.reshape(-1, 9))
    for stage in a.transfer_in:
        stage()
    centers = m.centers.numpy()
    i = centers[:, 1].argmax()
    vol = centers[i, 1]
    mu, lam = m.parameters.numpy()[:2]
    bulk = mu + lam
    # Isolate a single occupied cell and subtract its inertial load.
    op = a.solid_grid
    count = int(a.grid.layout.numpy()[0])
    cells = op.cells.numpy()
    row = np.flatnonzero(cells[:count, 0] == i)[0]
    corners = cells[row, 1:]
    cells[:, 0] = -1
    scale = 0.25 / m.settings.spacing
    signs = np.indices((2, 2, 2)).reshape(3, -1).T * 2 - 1
    x = a.world.position_data[:count].numpy().copy()
    gradients = [
        np.diag([1.0, 1.0, -0.3]),
        np.diag([1.0, 1.0, 0.0]),
        np.zeros((3, 3)),
        Rotation.from_rotvec([0.2, 0.3, -0.1]).as_matrix(),
    ]
    rng = np.random.default_rng(904)
    for _ in range(25):
        left, right = Rotation.random(2, random_state=rng).as_matrix()
        gradients.append(left @ np.diag(np.exp(rng.uniform(-1.5, 1.2, 3))) @ right.T)
    for L in gradients:
        a.world.position_data[:count].copy_((x @ L.T).astype(np.float32))
        cells[row, 0] = -1
        op.cells.copy_(cells)
        op.prepare()
        inertia = a.data.rhs.numpy().reshape(-1, 3)[corners]
        cells[row, 0] = i
        op.cells.copy_(cells)
        op.prepare()
        forces = a.data.rhs.numpy().reshape(-1, 3)[corners] - inertia
        P = -forces.T @ signs / (8 * scale * vol)
        shear, volume = op.tangent.numpy()[row].astype(float).reshape(2, 3, 3)
        H = (np.kron(np.eye(3), shear) + np.outer(volume, volume)) / (scale**2 * vol)
        cof = np.cross(np.roll(L, -1, axis=0), np.roll(L, -2, axis=0))
        f = history[:2].astype(float)
        j = np.linalg.det(f)
        B = (f @ f.transpose(0, 2, 1)).mean(axis=0)
        pressure = bulk * np.linalg.det(L) * np.mean(j**2) - (mu + bulk) * j.mean()
        np.testing.assert_allclose(P, mu * L @ B + pressure * cof, atol=0.6, rtol=2e-5)
        np.testing.assert_allclose(
            H,
            mu * np.kron(np.eye(3), B) + bulk * np.mean(j**2) * np.outer(cof, cof),
            atol=0.6,
            rtol=2e-5,
        )
        assert np.linalg.eigvalsh(H).min() >= 0
        if L[2, 2] <= 0 and np.array_equal(L[:2], np.eye(3)[:2]):
            assert P[2, 2] < 0
    assert not m.status.item()


@pytest.mark.usefixtures("both_transfers")
@pytest.mark.parametrize("sand", [False, True])
def test_recovered_trajectory(mpm_scenes, sand):
    frames = mpm_scenes.inverted(sand)
    assert min(f["min_J"] for f in frames) > 0.5
    assert max(f["max_J"] for f in frames) < 2
    if sand:
        assert frames[0]["Jp"] == 1.25
        assert abs(frames[-1]["Jp"] - 1.25) > 0.001


def test_signed_repair_and_sand_return():
    r = Rotation.from_rotvec([0.4, -0.2, 0.3]).as_matrix()
    q = Rotation.from_rotvec([0.25, 0.55, -0.3]).as_matrix()
    data = np.array(
        [
            [1.02, 0.8, -0.3],
            [0.95, 0, 1],
            [0.0, 0.0, 1.2],
            [0.0, 0.0, 0.0],
            [1.5, 0.65, 0.8],
            [1.4, 1.1, 1.1],
            [0.97, 0.97, 0.97],
        ]
    )
    f = (r @ (data[:, :, None] * np.eye(3)) @ q).astype(np.float32)
    m = MPMAlgo(
        np.tile([0.3] * 3, (len(f), 1)),
        0.0001,
        settings=MPMSettings(nodes=8, spacing=0.1),
        material=MPMSand(),
    )
    m.F.copy_(f.reshape(-1, 9))
    m.relax()
    out = m.F.numpy().reshape(-1, 3, 3)
    j = np.linalg.det(out)
    jp = m.plastic_volume.numpy()
    mu, lam, alpha = m.parameters.numpy()[:3]
    K = mu + lam
    assert m.status.item() == 0 and np.all(j > 0)
    np.testing.assert_allclose(jp[:4], 1.0)
    area = 1.02 * 0.8
    np.testing.assert_allclose(
        r.T @ out[0] @ q.T,
        np.diag([1.02, 0.8, (K + mu) * area / (mu + K * area**2)]),
        atol=2e-6,
    )
    np.testing.assert_allclose(j[4:] * jp[4:], np.linalg.det(f[4:]), atol=2e-6)
    np.testing.assert_allclose(out[6], f[6], atol=1e-6)
    assert jp[5] > 1 and jp[4] == 1
    tau = (
        mu * np.linalg.svd(out[4:], compute_uv=False) ** 2
        + (j[4:] * (K * (j[4:] - 1) - mu))[:, None]
    )
    yield_f = np.linalg.norm(
        tau - tau.mean(axis=1, keepdims=True), axis=1
    ) + alpha * tau.sum(axis=1)
    assert yield_f.max() < 0.1 and abs(yield_f[0]) < 0.1


@pytest.mark.parametrize("n", [1, 4, 6])
def test_two_patches(mpm_scenes, n):
    new = mpm_scenes.local_trial(True, n)
    assert new[0]["rows"] >= 3 and new[0]["dz"] < 0
    assert min(f["gap"] for f in new) > 0
    np.testing.assert_allclose([f["free_vz"] for f in new], -10.0, atol=2e-5)


def local_projection(mpm_scenes, mixed):
    m, s = mpm_scenes.local_scene(True, obstacle="tet" if mixed else None)
    solver = s._solvers[0]
    for stage in solver.assembly.transfer_in:
        stage()
    op = next(
        stage.__self__
        for stage in solver.local_grid_accept
        if getattr(stage, "__name__", None) == "intermediate"
    )
    return m, s, op


@pytest.mark.parametrize("edge", [0, 1])
@pytest.mark.parametrize("mixed", [False, True])
def test_cancelling_chord(mpm_scenes, edge, mixed):
    m, s, op = local_projection(mpm_scenes, mixed)
    mapped, weights, coverage, delta, pairs, live, normal, coeff = op.buffers[:8]
    count, cols, vals, bounds = op.buffers[11:15]
    a, b = mapped.numpy()[0, :2]
    w = weights.numpy()[0]
    dx = np.zeros(delta.shape, np.float32)
    dx[0, a, 2] = -0.01 / w[0]
    dx[0, b, 2] = 0.01 / w[1]
    delta.copy_(dx)
    op.cover()
    assert coverage.numpy()[0, m.nodes, 3] >= 0.07999
    pairs_np = np.zeros(pairs.shape, np.int32)
    pairs_np[:5] = [
        edge,
        m.nodes,
        m.nodes if edge else m.fem_offset,
        m.fem_offset,
        m.fem_offset,
    ]
    pairs.copy_(pairs_np)
    normals = np.zeros(normal.shape, np.float32)
    normals[0, 0, 2] = 1
    normal.copy_(normals)
    projections = np.zeros(coeff.shape, np.float32)
    projections.reshape(-1, 8)[:, :4] = 0.003
    coeff.copy_(projections)
    live.fill_(1)
    op.rows()
    n = int(count.item())
    assert n == 3 + edge
    stride = 1 if mixed else 3
    np.testing.assert_equal(cols.numpy()[2 * n : 2 * n + 2], [stride * a, stride * b])
    np.testing.assert_allclose(vals.numpy()[[0, n]], [1, -1], atol=1e-6)
    assert 0 < bounds.numpy()[0] < 0.31
    # Both endpoints now share the same four grid nodes. Merge their
    # contributions before screening so a zero row cannot block motion.
    aliases = mapped.numpy()
    aliases[1] = aliases[0]
    mapped.copy_(aliases)
    copied = weights.numpy()
    copied[1] = copied[0]
    weights.copy_(copied)
    pairs_np[1:5] = [
        m.nodes,
        m.nodes if edge else m.nodes + 1,
        m.nodes + 1,
        m.nodes + 1,
    ]
    pairs.copy_(pairs_np)
    op.rows()
    assert count.item() == 0


@pytest.mark.usefixtures("both_transfers")
def test_closed_surface_local_impact(mpm_scenes):
    frames = mpm_scenes.local_trial(True, 1, elastic=True)
    assert min(f["surface"] for f in frames) > 0
    assert min(f["gap"] for f in frames) > 0
    assert frames[0]["rows"] > 0 and frames[0]["dz"] < 0
    np.testing.assert_allclose([f["free_vz"] for f in frames], -10.0, atol=2e-5)


@pytest.mark.parametrize("removed", ["matrix_free", "sparse_transfer", "sorted_transfer", "stable_neo_hookean"])
def test_removed_mpm_routes(removed):
    with pytest.raises(TypeError, match=removed):
        MPMSettings(**{removed: False})


@pytest.mark.parametrize("snow", [False, True])
@pytest.mark.usefixtures("both_transfers")
def test_cohesive_return_and_recovery(snow):
    from enjade import Model, Simulation, SimulationCfg
    from enjade.model.particles import MPMClay, MPMSnow

    material = MPMSnow() if snow else MPMClay()
    cfg = MPMSettings(
        nodes=12, spacing=0.05, gravity=(0, 0, 0), sweeps=3
    )
    x = np.indices((3, 3, 3)).reshape(3, -1).T * 0.015 + 0.25
    m = MPMAlgo(x, 0.015**3, settings=cfg, material=material)
    R = Rotation.from_rotvec([0.2, 0.1, -0.5]).as_matrix()
    F = np.tile(R @ np.diag([1.08, 0.7, 1.0]), (len(x), 1, 1))
    F[0, 2] *= -1
    m.F.copy_(F.reshape(-1, 9))
    m.relax()
    out = m.F.numpy().reshape(-1, 3, 3)
    jp = m.plastic_volume.numpy()
    assert np.all(np.linalg.det(out) > 0)
    assert jp[0] == 1
    np.testing.assert_allclose(np.linalg.det(out)[1:] * jp[1:], 1.08 * 0.7, atol=2e-6)
    s = np.linalg.svd(out[1], compute_uv=False)
    if snow:
        np.testing.assert_allclose(s, [1.0075, 1, 0.975], atol=1.0e-6)
        assert jp[1] < 0.8
    else:
        assert jp[1] == 1
        assert np.linalg.norm(np.log(s) - np.log(s).mean()) == pytest.approx(
            0.04, abs=1e-6
        )
    model = Model.mesh([], planes=[(0, 0, 1, 0.2)], mpm=m)
    sim = Simulation(
        model, cfg=SimulationCfg(dt=cfg.dt, gravity=cfg.gravity, sweeps=cfg.sweeps)
    )
    sim.enable_graph()
    for _ in range(5):
        sim.step()
    assert m.status.item() == 0
    assert np.all(np.linalg.det(m.F.numpy().reshape(-1, 3, 3)) > 0)
    sim.reset([0])
    np.testing.assert_allclose(m.plastic_volume.numpy(), 1.0)


@pytest.mark.parametrize(
    "obstacle", ["tet", "static", "dynamic", "kinematic", "rotating"]
)
@pytest.mark.parametrize("graph,elastic", [(True, False), (False, True)])
def test_mixed_unit_impact(mpm_scenes, obstacle, graph, elastic):
    result, _, shape = mpm_scenes.mixed_trial(obstacle, graph=graph, elastic=elastic)
    frames = result["trials"]
    assert frames[0]["rows"] > 0
    assert min(f["gap"] for f in frames) > 0
    np.testing.assert_allclose([f["free_vz"] for f in frames], -10.0, atol=3e-5)
    assert frames[0]["near_vz"] > -9.9
    if obstacle in ("dynamic", "tet"):
        assert frames[0]["dz"] < 0
    elif obstacle == "rotating":
        assert np.ptp(shape[-1, 1::2, 2]) > 1e-4
        if not elastic:
            edge = shape[-1, 4] - shape[-1, 0]
            angle = np.arctan2(-edge[2], edge[0])
            assert 0.56 < angle <= 0.6 + 1e-6
    elif obstacle == "kinematic":
        assert frames[-1]["dz"] > 0
    else:
        np.testing.assert_array_equal(shape[0], shape[-1])


def test_mixed_inclined_plane(mpm_scenes):
    result, q, _ = mpm_scenes.mixed_trial("rotating", incline=True)
    assert np.min((q[:, :, 2] - q[:, :, 0] + 0.56) * 2**-0.5) >= 0.005 - 1e-6
    assert min(t["gap"] for t in result["trials"]) > 0
    assert result["trials"][-1]["free_vz"] > -9


def test_mixed_motion_groups():
    from types import SimpleNamespace as Record

    from enjade.solver.mpm_grid import _motion_groups

    model = Record(
        bodies=[Record(mode="static"), *[Record(mode="dynamic") for _ in range(4)]],
        joints=[
            Record(parent=i, child=j)
            for i, j in [(-1, 0), (0, 1), (1, 3), (0, 2), (3, 4)]
        ],
    )
    assert _motion_groups(model) == ([0, 1, 2, 1, 1], [0, 1, 4, 5], [0, 1, 3, 4, 2])


def test_mixed_large_graph(mpm_scenes):
    # A large grid uses a graph conditional around all intermediate passes.
    # Contact opens again on the last step. No old cap may survive it.
    _, x, verts = mpm_scenes.mixed_trial("dynamic", cap=8192, graph=False)
    captured, y, actual = mpm_scenes.mixed_trial("dynamic", cap=8192)
    assert captured["trials"][0]["rows"] > 0
    assert captured["trials"][-1]["rows"] == 0
    assert min(f["gap"] for f in captured["trials"]) > 0
    np.testing.assert_allclose(x, y, atol=2e-5)
    np.testing.assert_allclose(verts, actual, atol=2e-5)


@pytest.mark.parametrize("steps,speed", [(3, 10.0), (24, 1.25)])
@pytest.mark.parametrize("spatial", ["auto", True], ids=["default", "unit"])
def test_mixed_rotating_face(mpm_scenes, steps, speed, spatial):
    """The default route and explicit nodal solve must meet the same physical limits."""
    from enjade import SolverSettings

    assert SolverSettings().hybrid_dat_coordinates == "auto"
    result, q, shape = mpm_scenes.mixed_trial("rotating", spatial, steps=steps, speed=speed)
    assert result["coordinates"] == "unit"
    assert "local mixed grid DAT" in result["trials"][0]["solver"]
    assert min(f["gap"] for f in result["trials"]) > 0
    np.testing.assert_allclose(
        [f["free_vz"] for f in result["trials"]], -speed, atol=3e-5
    )
    axis = shape[-1, 4] - shape[-1, 0]
    assert np.arctan2(-axis[2], axis[0]) == pytest.approx(0.60, abs=2e-5)
    np.testing.assert_allclose(q[0, 16:, 2] - q[-1, 16:, 2], 0.125, atol=1e-5)


@pytest.mark.parametrize("mixed", [True, False])
def test_grid_sweep_diagonals(mpm_scenes, mixed):
    # With equal positive x and y displacement the full chord has zero
    # projection on (1,-1,0), yet a single accepted node can move along it.
    m, s, op = local_projection(mpm_scenes, mixed)
    mapped, weights, coverage, delta = op.buffers[:4]
    w = weights.numpy()[0]
    ids = mapped.numpy()[0, :4]
    assert np.min(w) > 0 and np.min(ids) >= 0
    axes = np.array(
        [
            [1, 0, 0],
            [0, 1, 0],
            [0, 0, 1],
            [1, 1, 0],
            [1, -1, 0],
            [1, 0, 1],
            [1, 0, -1],
            [0, 1, 1],
            [0, 1, -1],
        ]
    )
    corners = np.indices((2,) * 4).reshape(4, -1).T
    rng = np.random.default_rng(5973)
    for trial in range(12):
        x = np.zeros(delta.shape, dtype=np.float32)
        q = rng.normal(0, 0.005, (4, 3))
        if trial == 0:
            q = np.zeros((4, 3))
            q[0, 0] = q[1, 1] = 0.01
        x[0, ids, :3] = q / w[:, None]
        x[0, m.nodes, :3] = q.sum(axis=0)
        delta.copy_(x)
        op.cover()
        bend, radius = coverage.numpy()[0, m.nodes, 3:5]
        partial = corners @ q
        assert np.linalg.norm(partial, axis=1).max() <= radius + 1e-8
        high = np.maximum(q.sum(0) @ axes.T, 0)
        low = np.minimum(q.sum(0) @ axes.T, 0)
        pad = np.abs(axes).sum(1) * bend / 8
        assert np.all(partial @ axes.T <= high + pad + 1e-8)
        assert np.all(partial @ axes.T >= low - pad - 1e-8)


def test_mesh_budget_strides_mixed_rows(mpm_scenes, monkeypatch):
    """One worker block still sees all candidates and PCG rows."""
    from enjade.solver._schedule.policy import MeshBudget

    def run():
        m, sim = mpm_scenes.local_scene(True, obstacle="static", n=14, cap=2048)
        sim.enable_graph()
        sim.step()
        (report,) = sim.execution_report()
        rows = sim.dat_report()["final_rows"]
        assert rows > 128
        m.check()
        return report, rows, m.x.numpy(), sim.world.contact_snapshot(forces_only=True)

    ref, rows, x, contacts = run()
    assert ref["mpm"]["row_grid"] > 1
    with monkeypatch.context() as patch:
        patch.setattr(MeshBudget, "share", property(lambda self: 1))
        actual, count, q, bound = run()
    assert actual["grid"] == 1
    for key in ("share", "row_grid", "response_grid", "support_grid", "product_grid"):
        assert actual["mpm"][key] == 1
    assert not actual["mpm"]["shared_relaxation"]
    assert count == rows
    np.testing.assert_allclose(q, x, atol=2e-6, rtol=0)
    np.testing.assert_array_equal(bound["keys"], contacts["keys"])


def test_field_opening_retains_stationary_contacts(mpm_scenes):
    """Moving half of a loaded patch invalidates only its own contacts."""
    from enjade import Topology

    m, sim = mpm_scenes.local_scene(True, obstacle="static", n=16, cap=3072, fields=4)
    sim.enable_graph()
    sim.step()
    top = Topology(sim)
    for p, n in (([0.5, 0, 0], [1, 0, 0]), ([0, 0.247, 0], [0, 1, 0])):
        assert seed_crack(top, p, n, material="mpm", gap=0)
    old = sim.world
    live = old.contact_snapshot(forces_only=True)
    assert len(live["keys"]) > 128
    center = [0.315, 0.291, m.x.numpy()[0, 2]]
    event = seed_crack(top, center, [1, 0, 0], radius=0.043, gap=0.002, material="mpm")
    assert event and event.opening == 0.002
    moved = np.zeros(old.n, bool)
    moved[m.nodes : m.fem_offset] = event.side != 0
    ids = live["ids"]
    keep = ~np.any((ids >= 0) & moved[ids], axis=1)
    assert keep.any() and not keep.all()
    w = sim.world
    assert old is not w and w.n == old.n
    restored = w.contact_snapshot(forces_only=True)
    for name in ("keys", "ids", "weights", "normals", "stiffness", "lam"):
        np.testing.assert_array_equal(restored[name], live[name][keep])
    assert np.linalg.norm(restored["lam"]) > 0
    sim.step()
    w.model.mpm.check()
    h = w.contact_history
    count = int(h.control[1].item())
    assert count > keep.sum()
    active = h.previous.numpy()[:count]
    free = h.free.numpy()[: int(h.free_count.item())]
    np.testing.assert_array_equal(np.sort(np.r_[active, free]), np.arange(w.cap))


@pytest.mark.parametrize("spatial", ["auto", True], ids=["default", "unit"])
def test_mesh_budget_rebind_after_cut(mpm_scenes, spatial):
    from enjade import Simulation, SimulationCfg, Topology

    # Reserve more than one full field under the 27-node stencil bound.
    m, source = mpm_scenes.local_scene(True, obstacle="static", n=18, cap=18000, spatial=spatial)
    sim = Simulation(
        source.world.model,
        num_envs=2,
        cfg=SimulationCfg(
            dt=m.settings.dt,
            gravity=m.settings.gravity,
            sweeps=3,
            solver=source.requested_pcg_options,
        ),
    )
    before = sim.execution_report()
    assert before[0] == before[1] and before[0]["mpm"]["concurrent"] == 2
    sim.enable_graph()
    sim.step()
    previous = sim.worlds[0]
    live = previous.contact_snapshot(forces_only=True)
    assert len(live["keys"]) > 128 and np.linalg.norm(live["lam"]) > 0
    peer = sim._solvers[1]
    # Capture selects a route and stepping updates cache counters. Compare
    # the live peer immediately before and after the topology transaction.
    before = sim.execution_report()
    assert sum(before[1]["cache"]) == 2
    assert seed_crack(Topology(sim), [0.5, 0, 0], [1, 0, 0], index=0, material="mpm", gap=0)
    after = sim.execution_report()
    assert sim._solvers[1] is peer and after[1] == before[1]
    for w, report in zip(sim.worlds, after, strict=True):
        assert w.mesh_budget.concurrent == 2
        assert report["grid"] == w.mesh_budget.contact_grid(w)
        assert report["mpm"]["share"] == w.mesh_budget.share
        assert report["mpm"]["dat_coordinates"] == "unit"
    assert sim.worlds[0].model.mpm.fields == 2
    # Reserving more field slots grows PCG capacity only. No new
    # collision vertices were added by this particle cut.
    assert sim.worlds[0].n > sim.worlds[1].n
    assert after[0]["grid"] == after[1]["grid"]
    # The masked solver prefix shifts every collision feature by the same
    # amount. Persistent support IDs in the data packet must also move.
    current = sim.worlds[0]
    shift = current.n - previous.n
    restored = current.contact_snapshot(forces_only=True)
    for name in ("keys", "ids", "weights", "normals", "stiffness", "lam"):
        expected = live[name]
        if name in ("keys", "ids"):
            expected = np.where(expected >= 0, expected + shift, expected)
        np.testing.assert_array_equal(restored[name], expected)

    def carriers(w):
        h = w.contact_history
        slots = h.previous.numpy()[: h.control.numpy()[1]]
        return h.data.numpy().view(np.int32)[3:5, slots]

    np.testing.assert_array_equal(carriers(current), carriers(previous) + shift)
    h = current.contact_history
    occupied = h.previous.numpy()[: len(live["keys"])]
    free = h.free.numpy()[: int(h.free_count.item())]
    np.testing.assert_array_equal(
        np.sort(np.r_[occupied, free]), np.arange(current.cap)
    )
    for w, report in zip(sim.worlds, after, strict=True):
        nodes = w.model.mpm.nodes
        # Each rigid body contributes two rows in the mixed operator.
        demand = nodes + 2 + (nodes + 31) // 32
        assert report["mpm"]["product_grid"] == w.mesh_budget.resident_workers(w.mesh_budget.warp_grid(demand))
    sim.step()
    for w in sim.worlds:
        w.model.mpm.check()


@pytest.mark.parametrize("obstacle", [None, "tet", "rotating"])
@pytest.mark.parametrize(
    "local,spatial", [(False, "auto"), (False, True), (True, False)]
)
def test_mpm_mesh_rejects_nonlocal_contact(mpm_scenes, obstacle, local, spatial):
    with pytest.raises(ValueError, match="requires local grid DAT"):
        mpm_scenes.local_scene(local, obstacle=obstacle, spatial=spatial)


def test_grid_dat_rejects_solver_downgrade(mpm_scenes):
    _, sim = mpm_scenes.local_scene(True, obstacle="rotating", spatial="auto")
    with pytest.raises(ValueError, match="requires local grid DAT"):
        sim.solver_options.hybrid_dat_coordinates = None
    assert sim.solver_options.hybrid_dat_coordinates == "auto"
    assert sim.execution_report()[0]["mpm"]["dat_coordinates"] == "unit"
    sim.enable_graph()
    sim.step()
    sim.world.model.mpm.check()


@pytest.mark.parametrize("auto", [False, True])
def test_grid_dat_replacement(mpm_scenes, auto):
    from enjade import Model, Simulation, SimulationCfg, SolverSettings

    m, source = mpm_scenes.local_scene(True, obstacle="tet", spatial="auto")
    isolated = MPMAlgo(m.x.numpy(), .01**3, settings=m.settings, material=MPMSand())
    free = Model.mesh([], mpm=isolated)
    if not auto:
        settings = SolverSettings(hybrid_dat_coordinates=None, residual_forwarding=False)
        cfg = SimulationCfg(dt=m.settings.dt, gravity=m.settings.gravity, sweeps=m.settings.sweeps, solver=settings)
        sim = Simulation(free, cfg=cfg)
        sim.enable_graph()
        graph = sim.graph
        with pytest.raises(ValueError, match="requires local grid DAT"):
            sim.replace_world(0, source.world.model, None, None)
        assert sim.graph is graph and sim.world.model.mpm is isolated
        sim.step()
        isolated.check()
        return

    sim = source
    sim.enable_graph()
    _, replacement_scene = mpm_scenes.local_scene(True, obstacle="tet", spatial="auto")
    mesh = replacement_scene.world.model
    del replacement_scene
    for replacement, mode in ((free, None), (mesh, "unit")):
        sim.replace_world(0, replacement, None, None)
        assert sim.requested_pcg_options.hybrid_dat_coordinates == "auto"
        assert sim.effective_pcg_options[0].hybrid_dat_coordinates == mode
        report = sim.execution_report()[0]["mpm"]
        assert report["dat_coordinates"] == mode
        assert report["continuous_embedding"] is True
        sim.enable_graph()
        sim.step()
        sim.world.model.mpm.check()


def test_particle_sampling_rejects_off_plane_force_arm():
    from enjade import Model

    m = MPMAlgo(
        [[0.21, 0.25, 0.29]],
        0.01**3,
        material=MPMSand(),
        settings=MPMSettings(nodes=17, spacing=0.04, continuous_embedding=False),
    )
    with pytest.raises(ValueError, match="continuous_embedding"):
        Model.mesh([], mpm=m)


@pytest.mark.parametrize("elastic", [False, True])
@pytest.mark.parametrize("kind", ["mesh", "box", "cylinder", "sphere", "capsule", "convex"])
@pytest.mark.parametrize("affine", [False, True])
def test_grid_shape_impact(mpm_scenes, elastic, kind, affine, monkeypatch):
    from enjade.model.primitive import Primitive

    shape = dict(mesh=None, box=Primitive.box([.18, .18, .03]), cylinder=Primitive.cylinder(.18, .03),
                 sphere=Primitive.sphere(.03), capsule=Primitive.capsule(.025, .005), convex="convex")
    m, sim = mpm_scenes.local_scene(True, spatial="auto", obstacle="dynamic",
                                    elastic=elastic, affine=affine, primitive=shape[kind])
    assert sim.capture_run().launch(1).result()["error"] == 0
    m.check()
    z = m.x.numpy()[:, 2]
    # Only the near patch is blocked. The dynamic obstacle must receive the reaction.
    assert z[:len(z)//2].min() > z[len(z)//2:].min() + .001
    assert sim.world.body_pose.numpy()[0, 2] < .169999

    if elastic and kind != "mesh":
        # Replay the same step eagerly so the contract sees intermediate
        # accepted anchors, including the deformed body and moving skin.
        sim.reset()
        solver = sim._solvers[0]
        finish = solver.finish_outer
        seen = 0

        def checked(*args, **kwargs):
            nonlocal seen
            finish(*args, **kwargs)
            _check_skin_separation(sim.world, solver.dat)
            seen += 1

        monkeypatch.setattr(solver, "finish_outer", checked)
        sim.step()
        assert seen == sim.sweeps


def _check_skin_separation(world, dat):
    from solver_helpers import assert_surface, shape_distance
    from trimesh.triangles import closest_point

    from enjade.common.fields import Field, ShapeField

    data = world.integers.numpy().ravel()
    n = data[data[Field.shape_geometry] + ShapeField.triangles]
    start = data[Field.surface_tri_indices]
    triangles = data[start:start+3*n].reshape(n, 3)
    points = dat.integration.positions.numpy()[0]
    pose = dat.body.anchor.numpy()
    face = data[data[Field.contact_features]+1]
    ids = np.column_stack((np.zeros(n), np.full((n, 4), -1), face + np.arange(n))).astype(np.int32)
    result, status, normal = shape_distance(world, np.repeat(pose, n, 0), np.repeat(points[None], n, 0), ids)
    np.testing.assert_array_equal(status[:, 0], 1)
    # Independent host supports test the entire original triangle, even
    # when the nearest-point query reduced its carrier to an edge or vertex.
    q = pose[0, 0].astype(float)
    A = Rotation.from_quat(np.roll(q[3:], -1)).as_matrix() if len(q) == 7 else q[3:].reshape(3, 3).T
    shape, = world.model.bodies[0].collision_shapes
    tri = points[triangles].astype(float)
    support = np.array([shape.support(-A.T @ d) for d in normal])
    if support.ndim == 1:
        support = shape.vertices[support]
    lower = np.einsum("ijk,ik->ij", (support @ A.T + q[:3])[:, None] - tri, normal).min(1)
    assert (lower > 0).all()
    left, right = result[:, 1:4], result[:, 4:]
    assert_surface(shape, (left - q[:3]) @ np.linalg.inv(A.T))
    np.testing.assert_allclose(closest_point(tri, right.astype(float)), right, atol=2e-6, rtol=0)
    np.testing.assert_allclose(np.linalg.norm(left-right, axis=1), result[:, 0], atol=2e-7)
