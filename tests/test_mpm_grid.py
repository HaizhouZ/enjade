"""Focused checks for matrix-free finite-strain MPM and local grid DAT."""

import numpy as np
import pytest

from enjade.common import runtime as gpu
from enjade.model.particles import MPMAlgo, MPMSettings


def test_solid_only():
    with pytest.raises(ValueError, match="solid"):
        MPMAlgo(
            [[0.2, 0.2, 0.2]],
            0.001,
            settings=MPMSettings(),
            material=object(),
        )


@pytest.mark.parametrize("case", ["sand", "elastic", "slab", "tet"])
def test_matched_impact(mpm_scenes, case):
    native, ref = mpm_scenes.trial(case, False, 16, 48)
    result, snap = mpm_scenes.trial(case, True, 16, 48)
    assert result["initial"] == native["initial"]
    assert result["status"] == 0
    assert result["min_J"] > 0.5
    assert result["min_gap_m"][1] > 0
    np.testing.assert_allclose(result["min_gap_m"], native["min_gap_m"], atol=5e-5)
    for field, tol in (("x", 3e-5), ("v", 1e-3), ("F", 5e-4)):
        assert np.sqrt(np.mean((snap[field] - ref[field]) ** 2)) < tol
    if case == "sand":
        assert result["end_Jp"] > 1.1
        assert np.sqrt(np.mean((snap["Jp"] - ref["Jp"]) ** 2)) < 5e-4
        assert result["min_gap_m"][0] > 0.005
    if case == "elastic":
        assert result["min_J"] < 0.8 and result["end_height"] > result["min_height"]
    if case == "slab":
        assert -0.05 < result["slab_vz"] < -0.03
        assert abs(result["slab_vz"] - native["slab_vz"]) < 0.001
    if case == "tet":
        assert result["max_terminal_rows"] > 0
        assert result["fem_dz"] < -0.001
        assert result["min_gap_m"][0] >= 0.005
        np.testing.assert_allclose(snap["fem"], ref["fem"], atol=2e-5)


@pytest.mark.parametrize("mixed", [False, True])
def test_pcg_dispatch_and_compact_workspace(mpm_scenes, mixed):
    m, sim = mpm_scenes.tet(True, sweeps=4) if mixed else mpm_scenes.block(True, True, side=8, sweeps=4)
    owner = sim._solvers[0]
    pcg, data = owner.pcg, owner.assembly.data
    assert pcg.nodes == len(data.solution)
    assert pcg.history is None
    assert pcg.soft_result.data_ptr() == data.displacement.data_ptr()
    for name in ("unit_start", "unit_size", "bounds", "cache_control"):
        assert not hasattr(data, name)
    grid = owner.assembly.solid_grid.args
    work = pcg.workspace
    assert grid.r == work.residual.data_ptr()
    assert grid.p == work.direction.data_ptr()
    assert grid.ap == work.product.data_ptr()
    assert grid.z == work.preconditioned.data_ptr()
    assert grid.sum == work.sums.data_ptr()
    calls = []
    solve = pcg.solve

    def counted():
        calls.append(1)
        solve()

    pcg.solve = counted
    try:
        sim.step()
        m.check()
    finally:
        pcg.solve = solve
    assert len(calls) == sim.sweeps


def test_embedding_contact_operator(mpm_scenes):
    # Use an actual grid mapping with repeated nodes and inject one VT/EE
    # response. Check the lifted force, Jacobi block and a one-step PCG
    # solution against a CPU J^T K J oracle.
    m, sim = mpm_scenes.block(False, True, side=8, inner=1)
    sim.step()
    a = sim._solvers[0].assembly
    d = a.data
    n = int(a.grid.layout.numpy()[0])
    mapped = a.grid.mapped.numpy()
    weights = m.embedding_state.weights.numpy()
    ids = np.array([0, 1, 2, 2], dtype=np.int32)
    w = np.array([1.0, -0.3, -0.5, -0.2], dtype=np.float32)
    K = np.array(
        [[2.0, 0.2, 0.1], [0.2, 3.0, -0.1], [0.1, -0.1, 4.0]], dtype=np.float32
    )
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
    np.testing.assert_allclose(
        d.rhs.numpy()[: 3 * n].reshape(-1, 3), J[:, None] * f, atol=1e-6
    )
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


def test_default_transfer(mpm_scenes):
    def advance(kw):
        cfg = MPMSettings(nodes=13, spacing=0.05, boundary=1, gravity=(0, 0, 0), **kw)
        m = MPMAlgo(
            [[0.3, 0.3, 0.3]],
            0.01**3,
            [[0.05, 0, -0.1]],
            settings=cfg,
            material=mpm_scenes.MPMSand(),
        )
        sim = mpm_scenes.Simulation(
            mpm_scenes.Model.mesh([], mpm=m),
            cfg=mpm_scenes.SimulationCfg(
                dt=cfg.dt,
                gravity=cfg.gravity,
                sweeps=cfg.sweeps,
                solver=mpm_scenes.SolverSettings(inner=5, residual_forwarding=False),
            ),
        )
        assert sim._solvers[0].assembly.solid_grid is not None
        sim.step()
        return m.snapshot()

    default = advance({})
    disabled = advance({"sorted_transfer": False})
    for key in default:
        np.testing.assert_array_equal(default[key], disabled[key])


def test_active_capacity_failure(mpm_scenes):
    cfg = MPMSettings(
        nodes=13, spacing=0.05, boundary=1, active_node_capacity=4
    )
    m = MPMAlgo([[0.3, 0.3, 0.3]], 0.01**3, settings=cfg, material=mpm_scenes.MPMSand())
    sim = mpm_scenes.Simulation(
        mpm_scenes.Model.mesh([], mpm=m),
        cfg=mpm_scenes.SimulationCfg(
            dt=cfg.dt,
            gravity=cfg.gravity,
            sweeps=cfg.sweeps,
            solver=mpm_scenes.SolverSettings(inner=5, residual_forwarding=False),
        ),
    )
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
def test_fem_blocks_match_standalone(mpm_scenes, volume):
    """Isolate FEM with a distant particle and compare every compact block."""
    from solver_helpers import matrix

    q = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [0, 0, -1]]) * 0.05 + 0.2
    if volume:
        mesh = dict(tets=[[0, 1, 2, 3], [0, 2, 1, 4]], solid=(2e4, 0.3, 0))
    else:
        q = q[:4]
        mesh = dict(triangles=[[0, 1, 2], [1, 0, 3]], membrane=(2e3, 0.3, 0), bending=(0.01, 0), collision_thickness=0.0005)
    cfg = MPMSettings(nodes=13, spacing=0.05, boundary=1, gravity=(0, 0, 0), sweeps=3)
    options = mpm_scenes.SimulationCfg(
        dt=cfg.dt, gravity=cfg.gravity, sweeps=cfg.sweeps,
        solver=mpm_scenes.SolverSettings(inner=5, residual_forwarding=False),
    )
    plain = mpm_scenes.Simulation(mpm_scenes.Model.mesh(q, **mesh), cfg=options)
    plain.step()
    expected, _, _ = matrix(plain._solvers[0].pcg, raw=True)
    m = MPMAlgo([[0.45, 0.45, 0.45]], 0.01**3, settings=cfg, material=mpm_scenes.MPMSand())
    mixed = mpm_scenes.Simulation(mpm_scenes.Model.mesh(q, mpm=m, **mesh), cfg=options)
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
    from enjade import Model, Simulation, SimulationCfg

    if solid == "tet":
        m, s = mpm_scenes.tet(True)
    elif solid == "rigid":
        m, s, *_ = mpm_scenes.make_scene(dynamic=True, sweeps=4)
    elif solid == "particles":
        from enjade.model.particles import MPMSand

        # The slab columns lie in the second mask word after the two
        # tetrahedra. All three solid types use the same compact layout.
        src, _, _, slab = mpm_scenes.make_scene(dynamic=True, sweeps=4)
        m = MPMAlgo(
            src.x.numpy(),
            0.025**3,
            src.v.numpy(),
            material=MPMSand(),
            settings=src.settings,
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
            model,
            cfg=SimulationCfg(dt=m.settings.dt, gravity=m.settings.gravity, sweeps=4),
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

    def assemble():
        a.prepare_bulk()
        a.solid_grid.support()
        a.row_scan()
        a.call_columns()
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
    ids, h, total, x = assemble()
    assert len(ids) > 0
    g = int(a.grid.layout.numpy()[0])
    if solid == "planes":
        assert np.any((ids[:, 0] < g) & (ids[:, 1] < g) & (ids[:, 0] != ids[:, 1]))
    else:
        assert np.any(
            (ids[:, 0] < g) & (ids[:, 1] >= g + (8 if solid == "particles" else 0))
        )

    if m.particle_contacts:
        # Replay the frozen state with full-width support masks as an oracle.
        rows = a.data.rows[: 4 * len(x)].numpy()
        metadata = a.data.metadata[:total].numpy()
        args = op.args
        storage = gpu.empty((args.total, args.words), dtype=gpu.uint32)
        args.bits = storage.data_ptr()
        args.packed = 0
        a.data.metadata.zero_()
        full_ids, full_h, count, y = assemble()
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
