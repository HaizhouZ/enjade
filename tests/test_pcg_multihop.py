"""Exercise the optional single-factor GPU preconditioner on real assembly."""

from __future__ import annotations

from copy import copy
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import pytest
from solver_helpers import box, cloth, matrix, reference

from enjade.api import _compile
from enjade.api.simulation import Simulation, SimulationCfg, SolverSettings
from enjade.backend import runtime as gpu
from enjade.core.data import AssemblyData
from enjade.core.layout.primitive import Primitive
from enjade.solver.pcg.pcg_step import PCGAlgo
from enjade.solver.preconditioner.multihop_step import Multihop

if TYPE_CHECKING:
    from enjade.execution.dual_state_step import LinearSolve


def _pcg(solver: LinearSolve) -> PCGAlgo:
    if not isinstance(solver, PCGAlgo):
        raise TypeError("Expected mesh PCG")
    return solver


def _multihop(pcg: PCGAlgo) -> Multihop:
    if pcg.multihop is None:
        raise ValueError("Expected multihop preconditioner")
    return pcg.multihop


def _history(pcg: PCGAlgo) -> gpu.Tensor:
    if pcg.history is None:
        raise ValueError("Expected PCG history")
    return pcg.history


@dataclass(frozen=True)
class _FactorInput:
    nodes: int
    assembly: AssemblyData[gpu.Tensor]


@pytest.mark.parametrize("radius", [1, 2, 3])
@pytest.mark.parametrize("neighbors", [6, 9])
def test_multihop_factor(radius: int, neighbors: int):
    width = neighbors + 1
    model = cloth(11, height=0.022, pinned=True)
    obstacle = box(center=(0, 0, 0))
    obstacle.primitives = (Primitive.sphere(0.02),)
    model = _compile.attach_bodies(model, [obstacle])
    model.contact.capacity = 2048
    opts = SolverSettings(
        inner=4, pcg_radius=radius, pcg_neighbors=neighbors, affine_bodies=radius == 2
    )
    sim = Simulation(model, cfg=SimulationCfg(dt=1 / 240, sweeps=2, solver=opts))
    pcg = _pcg(sim.execution.solvers[0].pcg)
    solve = pcg.solve
    checked: list[int] = []

    def probe() -> None:
        a, _, free = matrix(pcg)
        h = _history(pcg).numpy().ravel().astype(float)
        b = pcg.assembly.rhs.numpy().astype(float)
        solve()
        x = pcg.assembly.solution.numpy(expected=np.float32).ravel()
        idx = _multihop(pcg).index.numpy(expected=np.int32)
        assert idx[0] == 0
        rows = idx[1:].reshape(-1, 66 + width)
        weights = (
            _multihop(pcg)
            .values.numpy(expected=np.float32)[: 9 * width * pcg.nodes]
            .reshape(-1, width, 3, 3)
        )
        factor = np.zeros_like(a)
        graph = (a.reshape(pcg.nodes, 3, pcg.nodes, 3) != 0).any(axis=(1, 3))
        reachable = np.linalg.matrix_power(graph, radius)
        for i, row in enumerate(rows):
            count = row[0]
            if not free[3 * i]:
                assert count == row[1] == 0
                continue
            assert 1 <= count <= width
            ids = row[2 : 2 + count]
            assert len(set(ids)) == count and ids[-1] == i and max(ids) == i
            assert reachable[i, ids].all()
            cols = (3 * ids[:, None] + np.arange(3)).ravel()
            sub = a[np.ix_(cols, cols)]
            v = np.linalg.solve(sub, np.eye(len(cols))[:, -3:])
            expected = np.linalg.solve(np.linalg.cholesky(v[-3:]), v.T)
            actual = weights[i, :count].transpose(1, 0, 2).reshape(3, -1)
            np.testing.assert_allclose(actual, expected, rtol=1e-3, atol=3e-5)
            factor[3 * i : 3 * i + 3, cols] = actual
            for slot, col in enumerate(ids):
                assert (
                    width * i + slot in rows[col, width + 2 : width + 2 + rows[col, 1]]
                )
        assert not x[~free].any()
        expected, _ = reference(a, factor.T @ factor, b, h, 3, True)
        np.testing.assert_allclose(x, expected, rtol=2e-3, atol=2e-7)
        checked.append(1)

    pcg.solve = probe
    sim.step()
    assert checked


@pytest.mark.parametrize("radius", [2, 3])
def test_multihop_capture(radius: int):
    sim = Simulation(
        cloth(11), cfg=SimulationCfg(sweeps=2, solver=SolverSettings(pcg_radius=radius))
    )
    run = sim.capture_run(record=3)
    run.launch(3)
    assert run.result()["error"] == 0
    assert (
        _multihop(_pcg(sim.execution.solvers[0].pcg)).index.numpy(expected=np.int32)[0]
        == 0
    )
    assert np.isfinite(run.records[0].positions.numpy(expected=np.float32)).all()


def test_multihop_failed_setup_uses_native():
    """A failed local pivot must discard the whole factor before iteration."""
    sim = Simulation(
        cloth(7, pinned=False),
        cfg=SimulationCfg(sweeps=2, solver=SolverSettings(pcg_radius=2)),
    )
    pcg = _pcg(sim.execution.solvers[0].pcg)
    hop = _multihop(pcg)
    native = PCGAlgo(
        copy(pcg.assembly),
        pcg.inner,
        residual_forwarding=pcg.residual_forwarding,
        budget=sim.execution.solvers[0].assembly.budget,
    )
    build = hop.build
    solve = pcg.solve
    checked: list[int] = []

    def bad_setup() -> None:
        # Only change the copy seen during setup. PCG sees the same SPD system.
        inverse = pcg.assembly.inverse
        modified = inverse.numpy()
        modified[0, 3] = -1e15
        pcg.assembly.inverse = inverse.clone().copy_(modified)
        try:
            build()
        finally:
            pcg.assembly.inverse = inverse

    def probe() -> None:
        history = _history(pcg).clone()
        solve()
        assert hop.index.numpy()[0] & 2
        x = pcg.assembly.solution.numpy()
        _history(native).copy_(history)
        native.solve()
        np.testing.assert_array_equal(x, pcg.assembly.solution.numpy())
        checked.append(1)

    hop.build = bad_setup
    pcg.solve = probe
    sim.step()
    assert checked


@pytest.mark.parametrize("radius", [2, 3])
@pytest.mark.parametrize("nodes", [17, 18, 33, 34, 64, 65])
@pytest.mark.parametrize("neighbors", [6, 9])
def test_multihop_transpose_tail(
    nodes: int, neighbors: int, radius: int, monkeypatch: pytest.MonkeyPatch
):
    """Star graph forces a single long transpose row across both cache boundaries."""
    from enjade.backend import runtime as gpu
    from enjade.backend.aot.dispatch import programs
    from enjade.core.data import AssemblyData
    from enjade.solver.pcg.pcg_step import PCGAlgo

    a = AssemblyData[gpu.Tensor](
        soft=nodes,
        solver_soft=nodes,
        body_dofs=6,
        geometry_n=nodes,
        static_work=2 * nodes,
        support_bound=2 * nodes,
    )
    a.rhs = gpu.tensor(np.linspace(-1, 2, 3 * nodes, dtype=np.float32))
    a.diagnostic = gpu.zeros((1, 3), dtype=gpu.int32)
    a.solution = gpu.empty((nodes, 3, 1))
    a.residual = gpu.empty_like(a.solution)
    a.soft_result = gpu.empty((nodes, 3))
    diag = np.eye(3, dtype=np.float32)
    a.inverse = gpu.tensor(np.tile(np.hstack([diag, diag]), (nodes, 1)))
    a.coefficients = gpu.tensor((-0.05 * diag).ravel())
    columns = np.r_[1:nodes, np.zeros(nodes - 1, dtype=np.int32)].astype(np.int32)
    a.metadata = gpu.tensor(np.column_stack((columns, np.zeros_like(columns))))
    rows = np.zeros((nodes, 4), dtype=np.int32)
    rows[:, 1] = np.arange(nodes - 1, 2 * nodes - 1)
    rows[1:, 0] = rows[:-1, 1]
    rows[:, 2] = rows[:, 1] - rows[:, 0]
    a.rows = gpu.tensor(rows.ravel())
    from enjade.core.budget import MeshBudget

    monkeypatch.setattr(MeshBudget, "share", property(lambda self: 1))
    pcg = PCGAlgo(a, inner=3, pcg_radius=radius, pcg_neighbors=neighbors)
    pcg.solve()
    index = _multihop(pcg).index.numpy(expected=np.int32)
    if nodes > 64:
        assert index[0] == 4
        return
    assert index[0] == 0
    assert index[2] == nodes
    width = neighbors + 1
    refs = index[width + 3 : width + 3 + nodes]
    np.testing.assert_array_equal(refs // width, np.arange(nodes))
    cached = a.solution.numpy()
    _history(pcg).zero_()
    stream = programs().solver.pcg.sparse_solver.kernel.solver_pcg_pcg(
        6, 0, width, 0, False
    )
    gpu.BoundLaunch.from_arguments(stream, pcg.solve_arguments)()
    np.testing.assert_array_equal(cached, a.solution.numpy())


@pytest.mark.parametrize("radius", [1, 2, 3])
def test_multihop_chain(radius: int):
    """The end vertex has just one direct neighbor. Expansion must still reach hop three."""

    from enjade.backend import runtime as gpu
    from enjade.core.data import AssemblyData
    from enjade.solver.preconditioner.multihop_step import Multihop

    a = AssemblyData[gpu.Tensor](soft=4, solver_soft=4, body_dofs=6)
    a.rhs = gpu.zeros(12)
    a.diagnostic = gpu.zeros((1, 3), dtype=gpu.int32)
    diag = np.eye(3, dtype=np.float32)
    a.inverse = gpu.tensor(np.tile(np.hstack([diag, diag]), (4, 1)))
    a.coefficients = gpu.tensor((-0.2 * diag).ravel())
    cols = np.asarray([1, 0, 2, 1, 3, 2], np.int32)
    a.metadata = gpu.tensor(np.column_stack((cols, np.zeros_like(cols))))
    rows = np.zeros((4, 4), dtype=np.int32)
    rows[:, 1] = [1, 3, 5, 6]
    rows[1:, 0] = rows[:-1, 1]
    rows[:, 2] = rows[:, 1] - rows[:, 0]
    a.rows = gpu.tensor(rows.ravel())
    stage = Multihop(_FactorInput(nodes=4, assembly=a), radius)
    stage.build()
    idx = stage.index.numpy(expected=np.int32)
    assert idx[0] == 0
    last = idx[1:].reshape(-1, 73)[-1]
    assert last[0] == radius + 1
    np.testing.assert_array_equal(last[2 : 2 + last[0]], [2, 1, 0][:radius] + [3])


@pytest.mark.parametrize("neighbors", [6, 9])
@pytest.mark.parametrize("joint", [False, True])
def test_multihop_adaptive_capture(neighbors: int, joint: bool):
    from contracts.scenes import make

    sim = make(
        n=2,
        joint=joint,
        pcg_radius=3,
        pcg_neighbors=neighbors,
        inner_rtol=1e-4,
        outer_speed=0.01,
    )
    run = sim.capture_run(record=8)
    run.launch(4).result()
    run.set_iteration_budget(outer=4, inner=7)
    status = run.launch(4).result()
    assert not status["error"] and status["completed"] == 8
    for report, rec in zip(sim.execution_report(), run.records, strict=True):
        if "inner" not in report or "outer" not in report:
            raise KeyError("Expected adaptive counters")
        assert report["inner"]["calls"] == report["outer"]["updates"]
        assert report["inner"]["updates"] <= 4 * 5 * 9 + 4 * 4 * 6
        assert np.isfinite(rec.positions.numpy(expected=np.float32)).all()


def test_multihop_packed_boundary():
    """Moving a free chain across the packed vertex-ID limit preserves its factor."""

    from enjade.backend import runtime as gpu
    from enjade.core.data import AssemblyData
    from enjade.solver.preconditioner.multihop_step import Multihop

    def tail(n: int):
        a = AssemblyData[gpu.Tensor](soft=n, solver_soft=n, body_dofs=6)
        a.rhs = gpu.zeros(3 * n)
        a.diagnostic = gpu.zeros((1, 3), dtype=gpu.int32)
        diag = np.eye(3, dtype=np.float32)
        inverse = np.zeros((3 * n, 6), np.float32)
        inverse[-12:] = np.tile(np.hstack((diag, diag)), (4, 1))
        a.inverse = gpu.tensor(inverse)
        a.coefficients = gpu.tensor((-0.15 * diag).ravel())
        cols = n - 4 + np.asarray([1, 0, 2, 1, 3, 2], np.int32)
        a.metadata = gpu.tensor(np.column_stack((cols, np.zeros_like(cols))))
        rows = np.zeros((n, 4), np.int32)
        rows[-4:, 1] = [1, 3, 5, 6]
        rows[1:, 0] = rows[:-1, 1]
        rows[:, 2] = rows[:, 1] - rows[:, 0]
        a.rows = gpu.tensor(rows.ravel())
        stage = Multihop(_FactorInput(nodes=n, assembly=a), 3)
        stage.build()
        idx = stage.index.numpy(expected=np.int32)
        assert idx[0] == 0
        last = idx[1:].reshape(n, 73)[-1]
        assert last[0] == 4
        np.testing.assert_array_equal(last[2:6] - n, [-2, -3, -4, -1])
        return stage.values.numpy()[63 * (n - 1) : 63 * (n - 1) + 36].copy()

    np.testing.assert_array_equal(tail(32768), tail(32769))
