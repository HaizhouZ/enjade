"""Focused checks for matrix-free finite-strain MPM and local grid DAT."""

import numpy as np
import pytest
from solver_helpers import box, grid_sim, matrix

from enjade import Model, MPMClay, Simulation, SimulationCfg, SolverSettings
from enjade.common import runtime as gpu
from enjade.model.particles import MPMAlgo, MPMMaterial, MPMSand, MPMSettings


def test_solid_only():
    with pytest.raises(ValueError, match="solid"):
        MPMAlgo([[0.2, 0.2, 0.2]], 0.001, settings=MPMSettings(), material=object())


@pytest.mark.parametrize("case", ["sand", "elastic", "slab", "tet"])
def test_matched_impact(mpm_scenes, case, force_transfer):
    def trial(binned):
        force_transfer(binned)
        if case == "tet":
            m, sim = mpm_scenes.tet()
        elif case == "slab":
            m, sim, *_ = mpm_scenes.make_scene(dynamic=True)
        else:
            m, sim = mpm_scenes.block(case == "sand")
        w = sim.world
        initial = [m.x, m.v, m.F, m.G, m.volume, w.position_data, w.model.surface_triangles]
        if case == "tet":
            initial.append(w.model.data.tet_indices)
        if case == "slab":
            initial.append(w.body_velocity)
        if m.is_plastic:
            initial.append(m.plastic_volume)
        initial = [t.numpy() for t in initial]
        sim.enable_graph()
        gaps, heights, jacobians, rows = [], [], [], []
        for _ in range(16 if case == "tet" else 48):
            sim.step()
            snap = m.snapshot()
            if case == "tet":
                interior, surface, snap["fem"] = mpm_scenes.tet_gap(m, sim)
                gaps.append((interior, surface))
                rows.append(sim.dat_report()["final_rows"])
            else:
                z = w.positions()[w.model.soft_vertex_count:, 2].max() if case == "slab" else .2
                gaps.append((snap["x"][:, 2].min() - z, m.embedding_state.positions.numpy()[:, 2].min() - z))
            heights.append(np.ptp(snap["x"][:, 2]))
            jacobians.append(np.linalg.det(snap["F"]).min())
        if case == "slab":
            snap["body_velocity"] = w.body_velocity.numpy()
            # Keep tracking the angular row after compaction, through step 64.
            assert min(g[0] for g in gaps) > 0
            for _ in range(16):
                sim.step()
                assert m.x.numpy()[:, 2].min() > w.positions()[w.model.soft_vertex_count:, 2].max()
            assert -.05 < w.body_velocity.numpy()[0, 2] < -.03
        assert all(np.isfinite(v).all() for v in snap.values())
        assert min(jacobians) > 0
        return initial, snap, np.min(gaps, axis=0), heights, min(jacobians), rows

    initial, ref, gaps, *_ = trial(False)
    actual, snap, gap, heights, min_j, rows = trial(True)
    for left, right in zip(initial, actual, strict=True):
        np.testing.assert_array_equal(left, right)
    assert min_j > .5 and gap[1] > 0
    np.testing.assert_allclose(gap, gaps, atol=5e-5)
    for field, tol in (("x", 3e-5), ("v", 1e-3), ("F", 5e-4)):
        assert np.sqrt(np.mean((snap[field] - ref[field]) ** 2)) < tol
    if case == "sand":
        assert snap["Jp"].mean() > 1.1
        assert np.sqrt(np.mean((snap["Jp"] - ref["Jp"]) ** 2)) < 5e-4
        assert gap[0] > 0.005
    if case == "elastic":
        assert min_j < 0.8 and heights[-1] > min(heights)
    if case == "slab":
        assert -0.05 < snap["body_velocity"][0, 2] < -0.03
        assert abs(snap["body_velocity"][0, 2] - ref["body_velocity"][0, 2]) < 0.001
    if case == "tet":
        assert max(rows) > 0
        assert snap["fem"][:, 2].mean() - .18 < -0.001
        assert gap[0] >= 0.005
        np.testing.assert_allclose(snap["fem"], ref["fem"], atol=2e-5)


def test_embedding_contact_operator(mpm_scenes):
    # Use an actual grid mapping with repeated nodes and inject one VT/EE
    # response. Check the lifted force, Jacobi block and a one-step PCG
    # solution against a CPU J^T K J oracle.
    m, sim = mpm_scenes.block(False, side=8, inner=1)
    sim.step()
    a = sim._solvers[0].assembly
    d = a.data
    n = int(a.grid.layout.numpy()[0])
    mapped = a.grid.mapped.numpy()
    weights = m.embedding_state.weights.numpy()
    ids = np.array([0, 1, 2, 2], dtype=np.int32)
    w = np.array([1.0, -0.3, -0.5, -0.2], dtype=np.float32)
    K = np.array([[2.0, 0.2, 0.1], [0.2, 3.0, -0.1], [0.1, -0.1, 4.0]], dtype=np.float32)
    f = np.array([0.7, -0.4, 0.1], dtype=np.float32)
    row = np.zeros((1, 1, 20), dtype=np.float32)
    row[0, 0, :4] = (ids + m.nodes).view(np.float32)
    row[0, 0, 4:8] = w
    row[0, 0, 8:11] = f
    row[0, 0, 11:17] = K[np.triu_indices(3)]
    a.contact_inputs[:, :1].copy_(gpu.tensor(row))
    a.contact_history.control[:, 1:2].fill_(1)
    a.contact_history.rows[:, :1].zero_()
    J = np.zeros(n)
    for i, vertex in enumerate(ids):
        for j, b in zip(mapped[vertex], weights[vertex], strict=True):
            if j >= 0:
                J[j] += w[i] * b
    d.inverse.zero_()
    d.rhs.zero_()
    a.solid_grid.contacts()
    np.testing.assert_allclose(d.rhs.numpy()[: 3 * n].reshape(-1, 3), J[:, None] * f, atol=1e-6)
    diag = d.inverse.numpy()[: 3 * n, 3:].reshape(-1, 3, 3)
    np.testing.assert_allclose(diag, J[:, None, None] ** 2 * K, atol=1e-6)
    # Isolate the contact contribution by nulling the material response.
    a.solid_grid.tangent.zero_()
    from enjade.common.fields import Field

    world = sim.worlds[0]
    mass_offset = int(world.integers.numpy()[Field.particle_mass])
    mass = world.scalars.numpy()[mass_offset : mass_offset + n] / m.settings.dt**2
    diag += mass[:, None, None] * np.eye(3)
    inv = d.inverse.numpy()
    inv[: 3 * n, 3:] = diag.reshape(-1, 3)
    d.inverse.copy_(gpu.tensor(inv))
    sim._solvers[0].pcg.solve()
    rhs = J[:, None] * f
    p = np.linalg.solve(diag.astype(float), rhs[:, :, None])[:, :, 0]
    ap = mass[:, None] * p + J[:, None] * (K @ (J @ p))
    x = p * (np.sum(rhs * p) / np.sum(ap * p))
    np.testing.assert_allclose(d.solution.numpy()[:n, :, 0], x, atol=2e-8, rtol=2e-4)


@pytest.mark.parametrize("pitch,fields,expected", [(1, 1, False), (.25, 1, True), (.25, 4, False)])
def test_default_transfer(pitch, fields, expected):
    # Same grid, particle count and capacity. Only spatial occupancy and
    # the storage required for reserved velocity fields differ.
    cfg = MPMSettings(nodes=12, spacing=.04, boundary=1, field_capacity=fields, active_node_capacity=1728, sweeps=3)
    x = (np.indices((8,) * 3).reshape(3, -1).T - 3.5) * pitch * cfg.spacing + .241
    m = MPMAlgo(x, .01**3, settings=cfg, material=MPMSand())
    sim = grid_sim(m)
    report = sim.execution_report()[0]["mpm"]
    assert report["occupied_bins"] == len(np.unique(np.floor(x / cfg.spacing - .5), axis=0))
    assert report["sorted_transfer"] is expected
    sim.step()
    m.check()


def test_bin_occupancy_distinguishes_fields_and_merges_materials():
    cfg = MPMSettings(nodes=12, spacing=.04)
    x = np.tile([.24, .24, .24], (4, 1))
    m = MPMAlgo(x, .01**3, settings=cfg, fragments=[0, 1, 0, 1],
                regions=[(2, MPMMaterial()), (2, MPMMaterial(young=10000))])
    assert m.occupied_bins == 2


def grid_options(cfg):
    return SimulationCfg(dt=cfg.dt, gravity=cfg.gravity, sweeps=cfg.sweeps,
                         solver=SolverSettings(inner=5, residual_forwarding=False))


def test_disjoint_particle_stencils():
    cfg = MPMSettings(nodes=16, spacing=.04, boundary=1)
    x = [[.16, .16, .16], [.36, .36, .36]]
    m = MPMAlgo(x, .01**3, settings=cfg, material=MPMMaterial())
    sim = Simulation(Model.mesh([], mpm=m), cfg=grid_options(cfg))
    sim.step()
    assert sim._solvers[0].assembly.grid.layout.numpy()[0] == m.nodes == 2 * 3**3


def test_active_capacity_failure():
    cfg = MPMSettings(nodes=13, spacing=0.05, boundary=1, active_node_capacity=4)
    m = MPMAlgo([[0.3, 0.3, 0.3]], 0.01**3, settings=cfg, material=MPMSand())
    sim = Simulation(Model.mesh([], mpm=m), cfg=grid_options(cfg))
    sim.enable_graph()
    with pytest.raises(RuntimeError, match="MPM"):
        sim.step()
    assert m.status.item() & 512


def _assembled_mixed(a):
    """Recreate both halves of the compact BSR without materializing n² blocks."""
    n = int(a.grid.layout.numpy()[2])
    rows = a.data.rows[: 4 * n].numpy().reshape(-1, 4)
    end = int(rows[-1, 1])
    ids = np.repeat(np.arange(n), rows[:, 1] - rows[:, 0])
    col, ref = a.data.metadata[:end].numpy().T
    assert np.all((ref & 2) == 0)
    assert np.all((ref >> 2) % 9 == 0)
    h = a.data.coefficients[: end * 9].numpy().reshape(-1, 3, 3)[(ref >> 2) // 9]
    transposed = ref & 1 != 0
    h[transposed] = h[transposed].transpose(0, 2, 1)
    mask = np.any(h != 0, axis=(1, 2))
    return np.column_stack((ids, col))[mask], h[mask], end


@pytest.mark.parametrize("volume", [False, True])
def test_fem_blocks_match_standalone(volume):
    """Isolate FEM with a distant particle and compare every compact block."""
    q = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [0, 0, -1]]) * 0.05 + 0.2
    if volume:
        mesh = dict(tets=[[0, 1, 2, 3], [0, 2, 1, 4]], solid=(2e4, 0.3, 0))
    else:
        q = q[:4]
        mesh = dict(triangles=[[0, 1, 2], [1, 0, 3]], membrane=(2e3, 0.3, 0), bending=(0.01, 0), collision_thickness=0.0005)
    cfg = MPMSettings(nodes=13, spacing=0.05, boundary=1, gravity=(0, 0, 0), sweeps=3)
    options = grid_options(cfg)
    plain = Simulation(Model.mesh(q, **mesh), cfg=options)
    plain.step()
    expected, _, _ = matrix(plain._solvers[0].pcg, raw=True)
    m = MPMAlgo([[0.45, 0.45, 0.45]], 0.01**3, settings=cfg, material=MPMSand())
    mixed = Simulation(Model.mesh(q, mpm=m, **mesh), cfg=options)
    mixed.step()
    m.check()
    assembly = mixed._solvers[0].assembly
    first = int(assembly.grid.layout.numpy()[0])
    ids, blocks, _ = _assembled_mixed(assembly)
    actual = np.zeros_like(expected)
    for (i, j), block in zip(ids - first, blocks, strict=True):
        if i >= 0 and j >= 0:
            actual[3*i:3*i+3, 3*j:3*j+3] = block
    assert np.any(expected[:3, 3:] != 0)
    np.testing.assert_allclose(actual, expected, rtol=2e-5, atol=2e-4)


@pytest.mark.parametrize("solid", ["tet", "rigid", "planes", "particles"])
def test_forward_contact_support(mpm_scenes, solid):
    if solid == "tet":
        m, s = mpm_scenes.tet()
    elif solid == "rigid":
        m, s, *_ = mpm_scenes.make_scene(dynamic=True, sweeps=4)
    elif solid == "particles":
        from enjade.model.particles import MPMSand

        # The slab columns lie in the second mask word after the two
        # tetrahedra. All three solid types use the same compact layout.
        src, _, _, slab = mpm_scenes.make_scene(dynamic=True, sweeps=4)
        m = MPMAlgo(
            src.x.numpy(), 0.025**3, src.v.numpy(), material=MPMSand(), settings=src.settings
        )
        q = np.vstack((np.zeros(3), np.eye(3) * 0.04)) + 0.42
        model = Model.mesh(
            np.vstack((q, q + [0.07, 0, 0])),
            tets=[[0, 1, 2, 3], [4, 5, 6, 7]],
            solid=(1e4, 0.3, 0),
            bodies=[slab],
            mpm=m,
        )
        s = Simulation(
            model, cfg=SimulationCfg(dt=m.settings.dt, gravity=m.settings.gravity, sweeps=4)
        )
    else:
        from enjade.model.particles import MPMClay

        cfg = MPMSettings(
            nodes=15,
            spacing=0.04,
            boundary=1,
            dt=0.002,
            gravity=(0, 0, -9.81),
            active_node_capacity=512,
        )
        x = (np.indices((5, 4, 3)).reshape(3, -1).T + 0.5) * 0.012 + [0.20, 0.23, 0.1]
        m = MPMAlgo(x, 0.012**3, material=MPMClay(), settings=cfg)
        q = np.vstack((np.zeros(3), np.eye(3) * 0.04)) + 0.35
        model = Model.mesh(
            np.vstack((q, q + [0.08, 0, 0])),
            tets=[[0, 1, 2, 3], [4, 5, 6, 7]],
            solid=(1e4, 0.3, 0),
            planes=[[0, 0, 1, 0.1], [1, 0, 0, 0.2]],
            pinned=[0],
        )
        model.add_mpm(m)
        s = Simulation(model, cfg=SimulationCfg(dt=cfg.dt, gravity=cfg.gravity))
    s.enable_graph()
    s.step()
    m.check()
    a = s._solvers[0].assembly

    history = s._solvers[0].pcg.history
    saved = history.clone() if history is not None else None

    def assemble(grid):
        if history is not None:
            history.copy_(saved)
        a.prepare_bulk()
        grid.support()
        a.row_scan()
        grid.columns()
        a.call_numeric()
        a.call_grid_contact()
        if a.call_plane_blocks is not None:
            a.call_plane_blocks()
        m.check()
        ij, blocks, count = _assembled_mixed(a)
        s._solvers[0].pcg.solve()
        assert not np.any(a.data.diagnostic.numpy())
        n = int(a.grid.layout.numpy()[2])
        return ij, blocks, count, a.data.solution[:n].numpy()

    op = a.solid_grid
    ids, h, total, x = assemble(op)
    assert len(ids) > 0
    g = int(a.grid.layout.numpy()[0])
    if solid == "planes":
        assert np.any((ids[:, 0] < g) & (ids[:, 1] < g) & (ids[:, 0] != ids[:, 1]))
    else:
        assert np.any((ids[:, 0] < g) & (ids[:, 1] >= g + (8 if solid == "particles" else 0)))

    if m.particle_contacts:
        # Replay the frozen state with full-width support masks as an oracle.
        rows = a.data.rows[: 4 * len(x)].numpy()
        metadata = a.data.metadata[:total].numpy()
        nodes = len(a.data.solution)
        a.grid.bits = gpu.empty((nodes, (nodes + 31) // 32), dtype=gpu.uint32)
        a.grid_words = 0
        full = type(op)(a, op.grid_only)
        a.data.metadata.zero_()
        full_ids, full_h, count, y = assemble(full)
        assert count == total
        # Check every stored column and coefficient reference, including
        # structural zeros discarded by _assembled_mixed.
        np.testing.assert_array_equal(rows, a.data.rows[: 4 * len(y)].numpy())
        np.testing.assert_array_equal(metadata, a.data.metadata[:total].numpy())
        np.testing.assert_array_equal(ids, full_ids)
        np.testing.assert_allclose(h, full_h, rtol=2e-5, atol=1e-5)
        # The block preconditioner couples all three components. Compare
        # the vector error per block so rotating the axes cannot change
        # acceptance for a near-zero component of a nonzero displacement.
        error = np.linalg.norm(x - y, axis=1)
        scale = np.linalg.norm(y, axis=1)
        assert np.all(error <= 1e-10 + 2e-5 * scale), (error.max(), scale.max())


def test_single_worker_covers_compact_grid(mpm_scenes, monkeypatch, both_transfers):
    from enjade.solver._schedule.policy import MeshBudget

    expected, ref = mpm_scenes.block(True, sweeps=4)
    monkeypatch.setattr(MeshBudget, "share", property(lambda self: 1))
    actual, sim = mpm_scenes.block(True, sweeps=4)
    assert sim.execution_report()[0]["pcg"]["workers"] == 1
    for _ in range(5):
        ref.step()
        sim.step()
    assert sim._solvers[0].assembly.grid.layout.numpy()[0] > 128
    # Atomic sums vary even across two runs with the same worker count.
    for field, rms in (("x", 2e-7), ("v", 1e-4), ("F", 5e-6), ("plastic_volume", 5e-6)):
        delta = getattr(actual, field).numpy() - getattr(expected, field).numpy()
        assert np.sqrt(np.mean(delta**2)) < rms
        assert np.max(np.abs(delta)) < 30 * rms


def test_rigid_cross_block_with_distant_grid():
    """The compact contact Jacobian and mesh peer words give the same impact."""
    def impact(count, grid=False):
        bodies = [box(center=(.2, .2, .2))]
        bodies.extend(box(mode="static", center=(.08 + i % 6 * .06, .34 + i // 6 * .06, .21))
                      for i in range(count - 2))
        bodies.append(box(center=(.242, .2, .2)))
        bodies[-1].velocity[0] = -.6
        cfg = MPMSettings(nodes=16, spacing=.05, boundary=1, dt=.002, sweeps=5, gravity=(0, 0, 0))
        m = MPMAlgo([[.59] * 3], .01**3, material=MPMClay(), settings=cfg) if grid else None
        sim = Simulation(Model.mesh([], bodies=bodies, mpm=m), cfg=SimulationCfg(
            dt=cfg.dt, sweeps=cfg.sweeps, gravity=cfg.gravity, solver=SolverSettings(inner=6, linesearch=False)))
        sim.enable_graph()
        for _ in range(4):
            sim.step()
        return sim.world.body_velocity.numpy()[[0, -1]]

    expected = impact(2)
    assert np.all(expected[:, 0] < -.2)
    for result in (impact(32), impact(33), impact(2, grid=True)):
        np.testing.assert_allclose(result, expected, atol=2e-5)
