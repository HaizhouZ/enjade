"""Focused checks for matrix-free finite-strain MPM and local grid DAT."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING

import mpm_scenes
import numpy as np
import numpy.typing as npt
import pytest
from negative_helpers import expect_failure
from solver_helpers import box, gap_target, grid_masses, grid_sim, matrix

import enjade as ej
from enjade import (
    ContactModel,
    ContactSettings,
    Model,
    MPMClay,
    Simulation,
    SimulationCfg,
    SolverSettings,
)
from enjade.api import _compile
from enjade.backend import runtime as gpu
from enjade.core.data import MatrixFreeWorkspace
from enjade.domains.mpm.particles import MPMAlgo, MPMMaterial, MPMSand, MPMSettings
from enjade.solver.pcg.pcg_step import PCGAlgo

if TYPE_CHECKING:
    from enjade.solver.assembly.mpm_step import MPMAssemblyAlgo
    from enjade.solver.hybrid_dat.grid import SolidGrid


def test_solid_only():
    expect_failure(
        MPMAlgo,
        ValueError,
        "solid",
        [[0.2, 0.2, 0.2]],
        0.001,
        settings=MPMSettings(),
        material=object(),
    )


@pytest.mark.parametrize("case", ["sand", "elastic", "slab", "tet"])
def test_matched_impact(case: str, force_transfer: Callable[[bool], None]):
    def trial(binned: bool):
        force_transfer(binned)
        if case == "tet":
            m, sim = mpm_scenes.tet()
        elif case == "slab":
            m, sim, *_ = mpm_scenes.make_scene(dynamic=True)
        else:
            m, sim = mpm_scenes.block(case == "sand")
        w = sim.world
        assert isinstance(w.model.surface_triangles, gpu.Tensor)
        initial = [
            m.x,
            m.v,
            m.F,
            m.G,
            m.volume,
            w.position_data,
            w.model.surface_triangles,
        ]
        if case == "tet":
            assert isinstance(w.model.data.tet_indices, gpu.Tensor)
            initial.append(w.model.data.tet_indices)
        if case == "slab":
            initial.append(w.body_velocity)
        if m.is_plastic:
            initial.append(m.plastic_volume)
        baseline = [t.numpy() for t in initial]
        sim.enable_graph()
        gaps: list[tuple[float, float]] = []
        heights: list[float] = []
        jacobians: list[float] = []
        rows: list[int] = []
        snap: dict[str, np.ndarray] = {}
        for _ in range(16 if case == "tet" else 48):
            sim.step()
            state = m.snapshot()
            snap = {key: np.asarray(value) for key, value in state.items()}
            if case == "tet":
                interior, surface, snap["fem"] = mpm_scenes.tet_gap(m, sim)
                gaps.append((interior, surface))
                report = sim.dat_report()
                assert "final_rows" in report
                rows.append(report["final_rows"])
            else:
                z = (
                    w.positions()[w.model.soft_vertex_count :, 2].max()
                    if case == "slab"
                    else 0.2
                )
                gaps.append(
                    (
                        float(snap["x"][:, 2].min() - z),
                        float(
                            m.embedding_state.positions.numpy(expected=np.float32)[
                                :, 2
                            ].min()
                            - z
                        ),
                    )
                )
            heights.append(np.ptp(snap["x"][:, 2]))
            jacobians.append(np.linalg.det(snap["F"]).min())
        if case == "slab":
            snap["body_velocity"] = w.body_velocity.numpy(expected=np.float32)
            # Keep tracking the angular row after compaction, through step 64.
            assert min(g[0] for g in gaps) > 0
            for _ in range(16):
                sim.step()
                assert (
                    m.x.numpy(expected=np.float32)[:, 2].min()
                    > w.positions()[w.model.soft_vertex_count :, 2].max()
                )
            assert -0.05 < w.body_velocity.numpy(expected=np.float32)[0, 2] < -0.03
        assert all(np.isfinite(v).all() for v in snap.values())
        assert min(jacobians) > 0
        return (
            baseline,
            snap,
            np.asarray(gaps).min(axis=0),
            heights,
            min(jacobians),
            rows,
        )

    initial, ref, gaps, *_ = trial(False)
    actual, snap, gap, heights, min_j, rows = trial(True)
    for left, right in zip(initial, actual, strict=True):
        np.testing.assert_array_equal(left, right)
    assert min_j > 0.5 and gap[1] > 0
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
        assert snap["fem"][:, 2].mean() - 0.18 < -0.001
        assert gap[0] >= 0.005
        np.testing.assert_allclose(snap["fem"], ref["fem"], atol=2e-5)


@pytest.mark.parametrize("pressure", [False, True])
def test_embedding_contact_operator(pressure: bool):
    # One embedded point against a FEM edge with a repeated endpoint.
    # Compare the actual mixed assembly and PCG against dense J^T K J.
    cfg = MPMSettings(
        nodes=13,
        spacing=0.05,
        boundary=1,
        sweeps=3,
        gravity=(0, 0, 0),
        implicit_boundary=pressure,
    )
    m = MPMAlgo([[0.31, 0.24, 0.35]], 0.01**3, settings=cfg)
    m, sim = mpm_scenes.simulation(mpm_scenes.impact_model(m), SolverSettings(inner=1))
    sim.step()
    a = mpm_scenes.grid_assembly(sim)
    d = a.data
    grid, _, n = map(int, a.grid.layout.numpy(expected=np.int32)[:3])
    ids = np.array(
        [m.nodes, m.fem_offset, m.fem_offset + 1, m.fem_offset + 1], dtype=np.int32
    )
    w = np.array([1.0, -0.3, -0.5, -0.2], dtype=np.float32)
    K = np.array(
        [[2.0, 0.2, 0.1], [0.2, 3.0, -0.1], [0.1, -0.1, 4.0]], dtype=np.float32
    )
    f = np.array([0.7, -0.4, 0.1], dtype=np.float32)
    row = np.zeros((1, 1, 20), dtype=np.float32)
    row[0, 0, :4] = ids.view(np.float32)
    row[0, 0, 4:8] = w
    row[0, 0, 8:11] = f
    row[0, 0, 11:17] = K[np.triu_indices(3)]
    assert a.contact_inputs is not None and a.contact_history is not None
    a.contact_inputs[:, :1].copy_(gpu.tensor(row))
    a.contact_history.control[:, 1:2].fill_(1)
    a.contact_history.rows[:, :1].zero_()
    J = np.zeros(n)
    for node, weight in zip(
        a.grid.mapped.numpy(expected=np.int32)[0],
        m.embedding_state.weights.numpy(expected=np.float32)[0],
        strict=True,
    ):
        if node >= 0:
            J[node] += weight
    J[grid : grid + 2] = w[1], w[2] + w[3]
    for call in a.solid_grid.pattern:
        call()
    # Isolate the contact operator with unit FEM mass and zero stiffness.
    a.solid_grid.tangent.zero_()
    d.factors.zero_()
    d.rhs.zero_()
    mass = np.ones(n)
    mass[:grid] = grid_masses(sim) / cfg.dt**2
    inertia = mass[:, None, None] * np.eye(3)
    inv = np.zeros_like(d.inverse.numpy(expected=np.float32))
    inv[: 3 * n, 3:] = inertia.reshape(-1, 3)
    d.inverse.copy_(gpu.tensor(inv))
    a.call_numeric()
    a.call_grid_contact()
    m.check()
    rhs = J[:, None] * f
    diag = J[:, None, None] ** 2 * K + inertia
    np.testing.assert_allclose(
        d.rhs.numpy(expected=np.float32)[: 3 * n].reshape(-1, 3), rhs, atol=1e-6
    )
    np.testing.assert_allclose(
        d.inverse.numpy(expected=np.float32)[: 3 * n, 3:].reshape(-1, 3, 3),
        diag,
        rtol=2e-7,
        atol=1e-6,
    )
    # Freeze the Jacobi blocks and scatter a pressure row to the same
    # free FEM vertex as the sparse term. Check Ap separately from p^T Ap.
    op = a.solid_grid
    jac = np.zeros((n, 3))
    if pressure:
        row = np.zeros((1, 12, 4), np.float32)
        row.view(np.int32)[:, :, 0] = -1
        for lane, node in enumerate((np.flatnonzero(J[:grid])[0], grid)):
            row.view(np.int32)[0, lane, 0] = node
            jac[node] = row[0, lane, 1:] = (-1) ** lane * np.array([1.0, -0.5, 0.25])
        op.pressure[:1].copy_(row)
        op.pressure_count.fill_(1)
    pcg = sim.execution.solvers[0].pcg
    assert isinstance(pcg.workspace, MatrixFreeWorkspace)
    pcg.solve()
    p = np.asarray(np.linalg.solve(diag, rhs[:, :, None]), dtype=np.float64)[:, :, 0]
    ap = mass[:, None] * p + J[:, None] * (K @ (J @ p))
    ap += jac * np.sum(jac * p)
    np.testing.assert_allclose(
        pcg.workspace.product[:n].numpy(expected=np.float32), ap, atol=2e-6, rtol=2e-4
    )
    alpha = float((rhs * p).sum()) / float((ap * p).sum())
    x = p * alpha
    np.testing.assert_allclose(
        d.solution.numpy(expected=np.float32)[:n, :, 0], x, atol=2e-8, rtol=2e-4
    )


@pytest.mark.parametrize("pitch,expected", [(1, False), (0.25, True)])
def test_default_transfer(pitch: float, expected: bool):
    cfg = MPMSettings(
        nodes=12, spacing=0.04, boundary=1, active_node_capacity=1728, sweeps=3
    )
    x = (np.indices((8,) * 3).reshape(3, -1).T - 3.5) * pitch * cfg.spacing + 0.241
    m = MPMAlgo(x, 0.01**3, settings=cfg, material=MPMSand())
    m, sim = grid_sim(m)
    schedule = sim.execution_report()[0]
    assert "mpm" in schedule
    report = schedule["mpm"]
    assert report["occupied_bins"] == len(
        np.unique(np.floor(x / cfg.spacing - 0.5), axis=0)
    )
    assert report["sorted_transfer"] is expected
    sim.step()
    m.check()


def test_bin_occupancy_merges_materials():
    cfg = MPMSettings(nodes=12, spacing=0.04)
    x = np.tile([0.24, 0.24, 0.24], (4, 1))
    m = MPMAlgo(
        x,
        0.01**3,
        settings=cfg,
        regions=[(2, MPMMaterial()), (2, MPMMaterial(young=10000))],
    )
    assert m.occupied_bins == 1


def grid_options(cfg: MPMSettings):
    return SimulationCfg(
        dt=cfg.dt,
        gravity=cfg.gravity,
        sweeps=cfg.sweeps,
        solver=SolverSettings(inner=5, residual_forwarding=False),
    )


def test_disjoint_particle_stencils():
    cfg = MPMSettings(nodes=16, spacing=0.04, boundary=1)
    x = [[0.16, 0.16, 0.16], [0.36, 0.36, 0.36]]
    m = MPMAlgo(x, 0.01**3, settings=cfg, material=MPMMaterial())
    sim = Simulation(_compile.mesh([], mpm=m), cfg=grid_options(cfg))
    sim.step()
    assert (
        mpm_scenes.grid_assembly(sim).grid.layout.numpy(expected=np.int32)[0]
        == m.nodes
        == 2 * 3**3
    )


def test_active_capacity_failure():
    cfg = MPMSettings(nodes=13, spacing=0.05, boundary=1, active_node_capacity=4)
    m = MPMAlgo([[0.3, 0.3, 0.3]], 0.01**3, settings=cfg, material=MPMSand())
    sim = Simulation(_compile.mesh([], mpm=m), cfg=grid_options(cfg))
    sim.enable_graph()
    with pytest.raises(RuntimeError, match="MPM"):
        sim.step()
    assert sim.mpm is not None
    assert sim.mpm.status.numpy(expected=np.int32).item() & 512


def _assembled_mixed(
    a: MPMAssemblyAlgo,
) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.float32], int]:
    """Recreate both halves of the compact BSR without materializing n² blocks."""
    n = int(a.grid.layout.numpy(expected=np.int32)[2])
    rows = a.data.rows[: 4 * n].numpy(expected=np.int32).reshape(-1, 4)
    end = int(rows[-1, 1])
    ids = np.repeat(np.arange(n), rows[:, 1] - rows[:, 0])
    metadata = a.data.metadata[:end].numpy(expected=np.int32)
    col, ref = metadata[:, 0], metadata[:, 1]
    assert np.all((ref & 2) == 0)
    assert np.all((ref >> 2) % 9 == 0)
    h: npt.NDArray[np.float32] = (
        a.data.coefficients[: end * 9]
        .numpy(expected=np.float32)
        .reshape(-1, 3, 3)[(ref >> 2) // 9]
    )
    transposed = ref & 1 != 0
    h[transposed] = h[transposed].transpose(0, 2, 1)
    mask = np.any(h != 0, axis=(1, 2))
    return np.column_stack((ids, col))[mask], h[mask], end


@pytest.mark.parametrize("volume", [False, True])
def test_fem_blocks_match_standalone(volume: bool):
    """Isolate FEM with a distant particle and compare every compact block."""
    q = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [0, 0, -1]]) * 0.05 + 0.2

    def model(mpm: MPMAlgo | None = None):
        if volume:
            return _compile.mesh(
                q, tets=[[0, 1, 2, 3], [0, 2, 1, 4]], solid=(2e4, 0.3, 0), mpm=mpm
            )
        return _compile.mesh(
            q[:4],
            triangles=[[0, 1, 2], [1, 0, 3]],
            membrane=(2e3, 0.3, 0),
            bending=(0.01, 0),
            collision_thickness=0.0005,
            mpm=mpm,
        )

    cfg = MPMSettings(nodes=13, spacing=0.05, boundary=1, gravity=(0, 0, 0), sweeps=3)
    options = grid_options(cfg)
    plain = Simulation(model(), cfg=options)
    plain.step()
    owner = plain.execution.solvers[0].pcg
    assert isinstance(owner, PCGAlgo)
    expected, _, _ = matrix(owner, raw=True)
    m = MPMAlgo([[0.45, 0.45, 0.45]], 0.01**3, settings=cfg, material=MPMSand())
    mixed = Simulation(model(m), cfg=options)
    mixed.step()
    assert mixed.mpm is not None
    mixed.mpm.check()
    assembly = mpm_scenes.grid_assembly(mixed)
    first = int(assembly.grid.layout.numpy(expected=np.int32)[0])
    ids, blocks, _ = _assembled_mixed(assembly)
    actual = np.zeros_like(expected)
    for (i, j), block in zip(ids - first, blocks, strict=True):
        if i >= 0 and j >= 0:
            actual[3 * i : 3 * i + 3, 3 * j : 3 * j + 3] = block
    assert np.any(expected[:3, 3:] != 0)
    np.testing.assert_allclose(actual, expected, rtol=2e-5, atol=2e-4)


@pytest.mark.parametrize("solid", ["tet", "rigid", "planes", "particles"])
def test_forward_contact_support(solid: str):
    if solid == "tet":
        m, s = mpm_scenes.tet()
    elif solid == "rigid":
        m, s, *_ = mpm_scenes.make_scene(dynamic=True, sweeps=4)
    elif solid == "particles":
        from enjade.domains.mpm.particles import MPMSand

        # The slab columns lie in the second mask word after the two
        # tetrahedra. All three solid types use the same compact layout.
        src, _, slab = mpm_scenes.make_scene(dynamic=True, sweeps=4)
        m = MPMAlgo(
            src.x.numpy(expected=np.float32),
            0.025**3,
            src.v.numpy(expected=np.float32),
            material=MPMSand(),
            settings=src.settings,
        )
        q = np.vstack((np.zeros(3), np.eye(3) * 0.04)) + 0.42
        model = _compile.mesh(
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
        from enjade.domains.mpm.particles import MPMClay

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
        model = ej.SceneCfg(
            fem=ej.MeshCfg(
                positions=np.vstack((q, q + [0.08, 0, 0])),
                tets=[[0, 1, 2, 3], [4, 5, 6, 7]],
                solid=(10000.0, 0.3, 0),
                pinned=[0],
            ),
            planes={
                "plane0": ej.PlaneCfg(normal=(0, 0, 1), offset=0.1),
                "plane1": ej.PlaneCfg(normal=(1, 0, 0), offset=0.2),
            },
        ).to_model()
        _compile.attach_mpm(model, m)
        s = Simulation(model, cfg=SimulationCfg(dt=cfg.dt, gravity=cfg.gravity))
    m = s.mpm
    assert m is not None
    s.enable_graph()
    s.step()
    m.check()
    a = mpm_scenes.grid_assembly(s)

    history = s.execution.solvers[0].pcg.history
    saved = history.clone() if history is not None else None

    def assemble(
        grid: SolidGrid,
    ) -> tuple[
        npt.NDArray[np.int64], npt.NDArray[np.float32], int, npt.NDArray[np.float32]
    ]:
        if history is not None:
            assert saved is not None
            history.copy_(saved)
        a.prepare_bulk()
        for call in grid.pattern:
            call()
        a.call_numeric()
        a.call_grid_contact()
        if a.call_plane_blocks is not None:
            a.call_plane_blocks()
        m.check()
        ij, blocks, count = _assembled_mixed(a)
        s.execution.solvers[0].pcg.solve()
        assert not np.any(a.data.diagnostic.numpy())
        n = int(a.grid.layout.numpy(expected=np.int32)[2])
        return ij, blocks, count, a.data.solution[:n].numpy(expected=np.float32)

    op = a.solid_grid
    ids, h, total, x = assemble(op)
    assert len(ids) > 0
    g = int(a.grid.layout.numpy(expected=np.int32)[0])
    if solid == "planes":
        assert np.any((ids[:, 0] < g) & (ids[:, 1] < g) & (ids[:, 0] != ids[:, 1]))
    else:
        assert np.any(
            (ids[:, 0] < g) & (ids[:, 1] >= g + (8 if solid == "particles" else 0))
        )

    # Replay the frozen state with full-width support masks as an oracle.
    rows = a.data.rows[: 4 * len(x)].numpy(expected=np.int32)
    metadata = a.data.metadata[:total].numpy(expected=np.int32)
    nodes = len(a.data.solution)
    a.grid.bits = gpu.empty((nodes, (nodes + 31) // 32), dtype=gpu.uint32)
    a.grid_words = 0
    full = type(op)(a, op.grid_only, s.world)
    a.data.metadata.zero_()
    full_ids, full_h, count, y = assemble(full)
    assert count == total
    # Check every stored column and coefficient reference, including
    # structural zeros discarded by _assembled_mixed.
    np.testing.assert_array_equal(
        rows, a.data.rows[: 4 * len(y)].numpy(expected=np.int32)
    )
    np.testing.assert_array_equal(
        metadata, a.data.metadata[:total].numpy(expected=np.int32)
    )
    np.testing.assert_array_equal(ids, full_ids)
    np.testing.assert_allclose(h, full_h, rtol=2e-5, atol=1e-5)
    # The block preconditioner couples all three components. Compare
    # the vector error per block so rotating the axes cannot change
    # acceptance for a near-zero component of a nonzero displacement.
    error = np.linalg.norm(x - y, axis=1)
    scale = np.linalg.norm(y, axis=1)
    assert np.all(error <= 1e-10 + 2e-5 * scale), (error.max(), scale.max())


def test_single_worker_covers_compact_grid(
    monkeypatch: pytest.MonkeyPatch, both_transfers: None
):
    from enjade.core.budget import MeshBudget

    expected, ref = mpm_scenes.block(True, sweeps=4)
    monkeypatch.setattr(MeshBudget, "share", property(lambda self: 1))
    actual, sim = mpm_scenes.block(True, sweeps=4)
    report = sim.execution_report()[0]
    assert "pcg" in report and report["pcg"]["workers"] == 1
    for _ in range(5):
        ref.step()
        sim.step()
    assert mpm_scenes.grid_assembly(sim).grid.layout.numpy(expected=np.int32)[0] > 128
    # Atomic sums vary even across two runs with the same worker count.
    for field, rms in (("x", 2e-7), ("v", 1e-4), ("F", 5e-6), ("plastic_volume", 5e-6)):
        delta: np.ndarray = (
            getattr(actual, field).numpy() - getattr(expected, field).numpy()
        )
        assert np.sqrt(np.mean(delta**2)) < rms
        assert np.max(np.abs(delta)) < 30 * rms


def test_rigid_cross_block_with_distant_grid():
    """The compact contact Jacobian and mesh peer words give the same impact."""

    def impact(count: int, grid: bool = False):
        bodies = [box(center=(0.2, 0.2, 0.2))]
        bodies.extend(
            box(mode="static", center=(0.08 + i % 6 * 0.06, 0.34 + i // 6 * 0.06, 0.21))
            for i in range(count - 2)
        )
        bodies.append(box(center=(0.242, 0.2, 0.2)))
        assert isinstance(bodies[-1].velocity, np.ndarray)
        bodies[-1].velocity[0] = -0.6
        cfg = MPMSettings(
            nodes=16, spacing=0.05, boundary=1, dt=0.002, sweeps=5, gravity=(0, 0, 0)
        )
        m = (
            MPMAlgo([[0.59] * 3], 0.01**3, material=MPMClay(), settings=cfg)
            if grid
            else None
        )
        sim = Simulation(
            _compile.mesh([], bodies=bodies, mpm=m),
            cfg=SimulationCfg(
                dt=cfg.dt,
                sweeps=cfg.sweeps,
                gravity=cfg.gravity,
                solver=SolverSettings(inner=6, linesearch=False),
            ),
        )
        sim.enable_graph()
        for _ in range(4):
            sim.step()
        return sim.world.body_velocity.numpy(expected=np.float32)[[0, -1]]

    expected = impact(2)
    assert np.all(expected[:, 0] < -0.2)
    for result in (impact(32), impact(33), impact(2, grid=True)):
        np.testing.assert_allclose(result, expected, atol=2e-5)


def test_implicit_particle_state(tmp_path: Path):
    cfg = MPMSettings(
        nodes=33,
        spacing=0.002,
        implicit_boundary=True,
        gravity=(0.0, 0.0, 0.0),
        dt=0.001,
        sweeps=5,
    )
    x = np.array([[0.016, 0.016, 0.016], [0.048, 0.048, 0.048]], "f")
    v = np.array([[0.1, -0.2, 0.05], [0.04, 0.06, 0.0]], "f")
    material = MPMClay()
    vol = 0.003**3
    from enjade import MPMCfg, SceneCfg

    block = MPMCfg(
        positions=x, rest_volumes=vol, velocities=v, settings=cfg, material=material
    )
    source = SceneCfg(mpm={"block": block}).to_model()
    path = tmp_path / "implicit.npz"
    source.save(path)
    model = Model.load(path)
    sim = Simulation(model)
    m = sim.mpm
    assert m is not None
    assert m.settings.implicit_boundary
    gradient = np.zeros((len(x), 9), "f")
    gradient[0, 0] = 125.0
    m.G.copy_(gradient)
    m.accumulated[:1].fill_(0.25)
    m.plastic_volume[:1].fill_(0.97)
    for call in mpm_scenes.grid_assembly(sim).transfer_in:
        call()
    weights = m.mass.numpy(expected=np.float32)
    assert len(weights) == len(x)
    assert len(m.embedding_state.positions) == len(x)
    np.testing.assert_allclose(weights.sum(), 2 * vol * material.density, rtol=1e-6)
    np.testing.assert_allclose(
        weights @ m.v.numpy(expected=np.float32),
        vol * material.density * v.sum(0),
        atol=1e-10,
    )
    np.testing.assert_allclose(m.accumulated.numpy(expected=np.float32), [0.25, 0.0])
    np.testing.assert_allclose(m.plastic_volume.numpy(expected=np.float32), [0.97, 1.0])
    sim.reset()
    initial = m.snapshot()
    np.testing.assert_array_equal(initial["x"], x)
    sim.step()
    assert len(m.snapshot()["x"]) == 2


def _indenter(
    blunt: bool,
    *,
    translation: tuple[float, float, float],
    velocity: tuple[float, float, float] = (0, 0, 0),
    mode: str = "dynamic",
):
    from enjade.core.layout.body_model import BodyModel

    a, h, mass = 0.0007, 0.01, 8.0e-5
    base = np.array([[a, 0, 0], [0, a, 0], [-a, 0, 0], [0, -a, 0]])
    p = np.vstack((base + [0, 0, h] if blunt else [[0, 0, h]], base))
    tri = [[0, 1, 2], [0, 2, 3], [0, 3, 4], [0, 4, 1], [1, 4, 3], [1, 3, 2]]
    if blunt:
        tri = [[0, 1, 2], [0, 2, 3], [4, 6, 5], [4, 7, 6]]
        for i in range(4):
            j = (i + 1) % 4
            tri.extend([[i, i + 4, j], [i + 4, j + 4, j]])
    inertia = mass * np.diag([h * h / 12 + a * a / 6] * 2 + [a * a / 3])
    return BodyModel(
        p - [0, 0, h / 2],
        np.asarray(tri, np.int32),
        mass,
        inertia,
        translation=translation,
        velocity=velocity,
        mode=mode,
    )


@pytest.mark.parametrize(
    "implicit, blunt, layered",
    [
        (False, False, False),
        (True, False, False),
        (True, True, False),
        (True, True, True),
    ],
)
def test_interstitial_pressure(implicit: bool, blunt: bool, layered: bool):
    """The same inertia, projected extent and motion in a particle gap."""
    cfg = MPMSettings(
        nodes=25,
        spacing=0.004,
        dt=0.001,
        sweeps=5,
        boundary=1,
        gravity=(0.0, 0.0, 0.0),
        implicit_boundary=implicit,
    )
    x = (np.indices((2, 2, 2)).reshape(3, -1).T - 0.5) * 0.004 + [0.04, 0.04, 0.05]
    # Put the impacted volume in the second field to exercise compact
    # interpolation and the external pressure gradient on a nonzero layer.
    if layered:
        x = np.vstack((x + [0.032, 0.0, 0.0], x))
    m = MPMAlgo(
        x,
        0.004**3,
        settings=cfg,
        material=MPMMaterial(young=30000.0, poisson=0.25, density=850.0),
        field_sizes=(8, 8) if layered else None,
    )
    tool = _indenter(blunt, translation=(0.04, 0.04, 0.039), velocity=(0.0, 0.0, 1.0))
    mass = tool.mass
    model = _compile.mesh(
        [],
        bodies=[tool],
        mpm=m,
        contact=ContactSettings(radius=0.00001, margin=0.0001, capacity=8192),
    )
    cfg_sim = SimulationCfg(
        dt=cfg.dt,
        sweeps=cfg.sweeps,
        gravity=cfg.gravity,
        solver=SolverSettings(inner=10, hybrid_dat_coordinates="unit"),
    )
    sim = Simulation(model, cfg=cfg_sim, cache_slack=0.0001)
    m = sim.mpm
    assert m is not None
    models = sim.world.contact_models
    assert {ContactModel.VT, ContactModel.EE, ContactModel.MPM_POINT} <= models
    assert (ContactModel.MPM_IMPLICIT in models) == implicit
    assert (
        ContactModel.MPM_POINT.dat == "embedded"
        and ContactModel.MPM_IMPLICIT.dat is None
    )
    assert len(model.surface_triangles) == len(tool.triangles)
    assert m.surface == len(m.mass) == len(x)
    run = sim.capture_run()
    for _ in range(2):
        run.reset()
        impulse = 0.0
        steps = 12
        for _ in range(steps):
            result = run.launch(1).result()
            assert (
                not result["error"]
                and "remaining" in result
                and not result["remaining"]
            )
            assert not np.any(sim.world.contact_snapshot(forces_only=True)["lam"])
            if implicit:
                grid = mpm_scenes.grid_assembly(sim).solid_grid
                impulse -= (
                    cfg.dt * grid.pressure_load.numpy(expected=np.float32)[:, 2].sum()
                )
        lost = mass * (1 - sim.world.body_velocity.numpy(expected=np.float32)[0, 2])
        gained = (
            m.mass.numpy(expected=np.float32) @ m.v.numpy(expected=np.float32)[:, 2]
        )
        if layered:
            # A velocity comes from differencing two float32 grid positions.
            ulp = np.spacing(np.float32(x.max()))
            np.testing.assert_allclose(
                m.v.numpy(expected=np.float32)[:8], 0.0, atol=2 * ulp / cfg.dt
            )
            np.testing.assert_allclose(
                m.x.numpy(expected=np.float32)[:8], x[:8], atol=steps * ulp, rtol=0.0
            )
        if implicit:
            assert (0.1 if blunt else 0.001) < lost / mass < (0.9 if blunt else 0.1)
            assert gained == pytest.approx(lost, rel=0.05)
            assert impulse == pytest.approx(lost, rel=0.05)
        else:
            assert abs(lost) + abs(gained) < 0.001 * mass


def _slab(boundary: int, z0: float, tool_z: float, center: float = 0.032):
    cfg = MPMSettings(
        nodes=19,
        spacing=0.004,
        dt=0.001,
        sweeps=5,
        boundary=boundary,
        gravity=(0.0, 0.0, 0.0),
        implicit_boundary=True,
    )
    x = np.indices((8, 8, 5)).reshape(3, -1).T * cfg.spacing + [0.018, 0.018, z0]
    m = MPMAlgo(
        x,
        cfg.spacing**3,
        settings=cfg,
        material=MPMMaterial(young=30000.0, poisson=0.25, density=850.0),
    )
    tool = _indenter(True, mode="kinematic", translation=(center, center, tool_z))
    model = _compile.mesh(
        [],
        bodies=[tool],
        mpm=m,
        contact=ContactSettings(friction=0.0, radius=0.00001, margin=0.0001),
    )
    sim = Simulation(
        model,
        cfg=SimulationCfg(
            dt=cfg.dt,
            sweeps=cfg.sweeps,
            gravity=cfg.gravity,
            solver=SolverSettings(inner=10, hybrid_dat_coordinates="unit"),
        ),
        cache_slack=0.0001,
    )
    m = sim.mpm
    assert m is not None
    run = sim.capture_run()
    grid = mpm_scenes.grid_assembly(sim).solid_grid
    return sim, run, grid, m


def test_interstitial_prestress(both_transfers: None):
    """Isolate Cauchy traction in a fixed, uniformly compressed layer."""
    sim, run, grid, m = _slab(7, 0.006, 0.008)
    for stretch in (1.0, 0.96, 0.93, 1.05):
        run.reset()
        history = m.F.numpy(expected=np.float32)
        history[:, 8] = stretch
        m.F.copy_(history)
        result = run.launch(1).result()
        assert not result["error"] and "remaining" in result and not result["remaining"]
        assert not np.any(sim.world.contact_snapshot(forces_only=True)["lam"])
        # The flat tip is fully immersed and its back cap is in air.
        # For F = diag(1, 1, s), sigma_zz = (lambda + 2 mu) (s - 1).
        measured = -grid.pressure_load.numpy(expected=np.float32)[:, 2].sum() / (
            2 * 0.0007**2
        )
        expected = max(0.0, 36000.0 * (1 - stretch)) * (2 * stretch - 1)
        assert measured == pytest.approx(expected, abs=0.2)


@pytest.mark.parametrize("over_particle", [False, True])
def test_indenter_hold_and_release(both_transfers: None, over_particle: bool):
    """The grid drives an uncovered gap and yields to a loaded point."""
    center = 0.034 if over_particle else 0.032
    sim, run, grid, m = _slab(3, 0.046, 0.038, center)
    approach = np.linspace(0.038, 0.042, 21)
    load: list[float] = []
    for z in np.r_[approach, np.full(60, approach[-1]), approach[::-1]]:
        sim.world.set_body_target(0, [center, center, z], [1.0, 0.0, 0.0, 0.0])
        result = run.launch(1).result()
        assert not result["error"] and "remaining" in result and not result["remaining"]
        point = sim.world.contact_snapshot(forces_only=True)["lam"]
        reaction = -grid.pressure_load.numpy(expected=np.float32)[:, 2].sum()
        if over_particle:
            if len(point) and np.any(point[:, 2]):
                assert reaction == 0.0
            load.append(np.abs(point[:, 2]).sum())
        else:
            assert not len(point)
            load.append(float(reaction))
        if len(load) == 81:
            assert m.F.numpy(expected=np.float32)[:, 8].min() < 0.9999
            # A static tool force alone does not establish material motion.
            assert (
                m.x.numpy(expected=np.float32).reshape(8, 8, 5, 3)[:, :, 0, 2].max()
                - 0.046
                > 0.5 * 0.003
            )
    assert load[0] == load[-1] == 0.0
    assert min(load[61:81]) > 0.1 * max(load) > 0.0


@pytest.mark.parametrize("target", ["bulk", "sheet", "rod"])
@pytest.mark.parametrize(
    "geometry", ["mesh", "sphere", "box", "capsule", "cylinder", "convex"]
)
@pytest.mark.parametrize("affine", [False, True])
def test_pressure_tools(target: str, geometry: str, affine: bool):
    """Probe an interstitial gap with no point contact to supply the impulse."""
    from enjade.core.layout.body_model import BodyModel
    from enjade.core.layout.primitive import ConvexPolyhedron, Primitive

    h, r = 0.004, 0.00055
    cfg = MPMSettings(
        nodes=25,
        spacing=h,
        dt=0.0002,
        sweeps=5,
        boundary=1,
        gravity=(0.0, 0.0, 0.0),
        implicit_boundary=True,
    )
    receiver, _ = gap_target(target, h, MPMMaterial(young=30000.0))
    m = MPMAlgo(
        receiver.positions,
        receiver.rest_volumes,
        settings=cfg,
        material=receiver.material,
    )
    tool = _indenter(True, translation=(0.04, 0.04, 0.0448), velocity=(0.0, 0.0, 0.3))
    if geometry != "mesh":
        prim = {
            "box": Primitive.box([r, r, r]),
            "sphere": Primitive.sphere(r),
            "capsule": Primitive.capsule(r * 0.75, r * 0.25),
            "cylinder": Primitive.cylinder(r, r),
        }
        convex_parts = ()
        primitives = ()
        if geometry == "convex":
            parts = ConvexPolyhedron(
                tool.points, tuple(np.asarray(tool.triangles, dtype=np.int32))
            )
            convex_parts = (parts,)
        else:
            primitives = (prim[geometry],)
        z = 0.0448 if geometry == "convex" else 0.05 - r - 0.0002
        tool = BodyModel(
            np.empty((0, 3), np.float32),
            np.empty((0, 3), np.int32),
            tool.mass,
            tool.inertia,
            translation=(0.04, 0.04, z),
            velocity=(0.0, 0.0, 0.3),
            primitives=primitives,
            convex_parts=convex_parts,
        )
    model = _compile.mesh(
        [],
        bodies=[tool],
        mpm=m,
        contact=ContactSettings(radius=0.00001, margin=0.0001, capacity=8192),
    )
    sim = Simulation(
        model,
        cfg=SimulationCfg(
            dt=cfg.dt,
            sweeps=5,
            gravity=cfg.gravity,
            solver=SolverSettings(
                inner=10,
                hybrid_dat_coordinates="unit",
                affine_bodies=affine,
                joint_dat=affine,
            ),
        ),
    )
    m = sim.mpm
    assert m is not None
    assert ContactModel.MPM_IMPLICIT in sim.world.contact_models
    assert not sim.capture_run().launch(1).result()["error"]
    grid = mpm_scenes.grid_assembly(sim).solid_grid
    assert not np.any(sim.world.contact_snapshot(forces_only=True)["lam"])
    lost = tool.mass * (0.3 - sim.world.body_velocity.numpy(expected=np.float32)[0, 2])
    gained = m.mass.numpy(expected=np.float32) @ m.v.numpy(expected=np.float32)[:, 2]
    assert grid.pressure_count.item() and lost > 0 and gained > 0
    assert gained == pytest.approx(lost, rel=0.1, abs=2.0e-8)
    if target != "bulk":
        # A translation of the free grid does not translate the rigid tool.
        # Project only the pressure entries on grid nodes, without the tool.
        pcg = sim.execution.solvers[0].pcg
        rows = grid.pressure[: int(grid.pressure_count.item())].numpy(
            expected=np.float32
        )
        mass = grid_masses(sim)
        nodes = rows.view(np.int32)[:, :, 0]
        live = (nodes >= 0) & (nodes < len(mass))
        z = np.where(live[:, :, None], rows[:, :, 1:], 0.0).sum(axis=1)
        expected = np.eye(3) * mass.sum() / cfg.dt**2 + z.astype(float).T @ z
        assert isinstance(pcg, PCGAlgo)
        base = 2 * pcg.inner + 6
        actual = pcg.stats.numpy(expected=np.float32)[base : base + 3]
        np.testing.assert_allclose(actual, expected.diagonal(), rtol=2.0e-5)


def test_mixed_bundle_rejects_disabled_grid():
    from stflip_suite import mixture

    with pytest.raises(ValueError, match="requires local grid DAT"):
        Simulation(mixture(0.002, local_dat=False))


def test_grid_solver_settings():
    from contracts.scenes import particles

    from enjade.execution.settings import SolverComparison

    cfg = SimulationCfg(
        dt=0.001, sweeps=5, solver=SolverSettings(hybrid_dat_coordinates="unit")
    )
    sim = Simulation(_compile.mesh([], mpm=particles(), planes=[(0, 0, 1, 0)]), cfg=cfg)
    solver, batch = sim.execution.solvers[0], sim.runtime_batches[0]
    options = sim.solver_options
    options.linesearch = False
    options.linesearch_method = "integral"
    assert not sim.effective_pcg_options[0].linesearch
    assert sim.execution.solvers[0] is solver and sim.runtime_batches[0] is batch
    for comparison in (
        SolverComparison(analytic_motion_bounds=True),
        SolverComparison(analytic_scalar_final=True),
        SolverComparison(hybrid_final_ubt=True),
        SolverComparison(hybrid_ubt_jacobi_sweeps=2),
        SolverComparison(hybrid_joint_solver="primal_simplex_jacobi"),
    ):
        with pytest.raises(ValueError, match="Local grid DAT"):
            sim.solver_options = SolverSettings.mesh_hybrid(comparison=comparison)
    with pytest.raises(ValueError, match="scalar"):
        options.cloth_final_lp = "component"
    assert sim.execution.solvers[0] is solver and sim.runtime_batches[0] is batch
    sim.step()
