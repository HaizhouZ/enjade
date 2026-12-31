"""Fixed-budget and adaptive checks of the production mesh scheduler."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

import mpm_scenes
import numpy as np
import pytest
from contracts.scenes import make
from numpy.typing import NDArray

from enjade import MeshCfg, SceneCfg, Simulation, SimulationCfg, SolverSettings
from enjade.api import _compile

if TYPE_CHECKING:
    from pytest import MonkeyPatch

    from enjade.api.model import Model
    from enjade.backend.runtime import Tensor
    from enjade.core.budget import MeshBudget
    from enjade.core.search import PageGridReport, SearchCounts
    from enjade.execution.scheduler.execution import ExecutionReport, IterationReport
    from enjade.solver.hybrid_dat.joint_dat import JointBlockStep


def _anchor(report: ExecutionReport) -> SearchCounts:
    if "anchor" not in report:
        raise KeyError("anchor")
    return report["anchor"]


def _terminal(report: ExecutionReport) -> SearchCounts:
    if "terminal" not in report:
        raise KeyError("terminal")
    return report["terminal"]


def _inner(report: ExecutionReport) -> IterationReport:
    if "inner" not in report:
        raise KeyError("inner")
    return report["inner"]


def _outer(report: ExecutionReport) -> IterationReport:
    if "outer" not in report:
        raise KeyError("outer")
    return report["outer"]


def _cache(report: ExecutionReport) -> list[int]:
    if "cache" not in report:
        raise KeyError("cache")
    return report["cache"]


def _anchor_keys(report: ExecutionReport) -> list[list[int]]:
    if "anchor_keys" not in report:
        raise KeyError("anchor_keys")
    return report["anchor_keys"]


def _terminal_keys(report: ExecutionReport) -> list[list[int]]:
    if "terminal_keys" not in report:
        raise KeyError("terminal_keys")
    return report["terminal_keys"]


def _incremental_keys(report: ExecutionReport) -> list[list[int]]:
    if "incremental_keys" not in report:
        raise KeyError("incremental_keys")
    return report["incremental_keys"]


def _anchor_local(report: ExecutionReport) -> list[dict[str, int]]:
    if "anchor_local" not in report:
        raise KeyError("anchor_local")
    return report["anchor_local"]


def _incremental_local(report: ExecutionReport) -> list[dict[str, int]]:
    if "incremental_local" not in report:
        raise KeyError("incremental_local")
    return report["incremental_local"]


def _page_grids(report: ExecutionReport) -> PageGridReport:
    if "page_grids" not in report:
        raise KeyError("page_grids")
    return report["page_grids"]


def _route(report: ExecutionReport) -> str:
    if "route" not in report:
        raise KeyError("route")
    return report["route"]


def _assert_candidates(report: ExecutionReport, *, require_pairs: bool = False) -> None:
    for key, rows in (
        ("anchor_keys", _anchor_keys(report)),
        ("incremental_keys", _incremental_keys(report)),
        ("terminal_keys", _terminal_keys(report)),
    ):
        for native, scheduled, errors in rows:
            assert native == scheduled and errors == 0, (key, report)
            if require_pairs:
                assert native > 0, (key, report)


def replay(sim: Simulation, refill: bool):
    run = sim.capture_run(record=12)
    assert run.independent
    if refill:
        status = run.launch([5, 0]).result()
        if "worlds" not in status:
            raise ValueError("Expected independent run clocks")
        assert [w["completed"] for w in status["worlds"]] == [5, 0]
        run.launch([7, 12])
    else:
        run.launch(12)
    out = run.result()
    assert out["completed"] == 12 and not out["error"]
    return np.stack([r.positions.numpy() for r in run.records])


@pytest.mark.parametrize("joint", [False, True])
@pytest.mark.parametrize("slack", [0.0, 0.001])
def test_forced_and_incremental_search(joint: bool, slack: float):
    ref = replay(make(joint=joint, slack=slack), False)
    sim = make(joint=joint, slack=slack, audit_contact_queues=True)
    np.testing.assert_array_equal(replay(sim, True), ref)
    for report in sim.execution_report():
        _assert_candidates(report)
        assert sum(_cache(report)) == 48
        if slack:
            assert "incremental_local" in report
            assert _anchor(report)["checks"] == 12
            assert _terminal(report)["checks"] == 12
        else:
            assert _route(report) == "traversal"


@pytest.mark.parametrize("joint", [False, True])
def test_adaptive_combined_and_budget_rebind(joint: bool):
    def run_steps(audit: bool):
        sim = make(
            n=1,
            joint=joint,
            outer_speed=0.01,
            inner_rtol=1e-4,
            audit_contact_queues=audit,
        )
        run = sim.capture_run(record=13)
        run.launch(6).result()
        run.set_iteration_budget(outer=4, inner=7)
        out = run.launch(7).result()
        assert out["completed"] == 13 and not out["error"]
        (report,) = sim.execution_report()
        assert _outer(report)["calls"] == 13
        assert 26 <= _outer(report)["updates"] == _inner(report)["calls"] <= 58
        assert _inner(report)["updates"] <= 6 * 5 * 9 + 7 * 4 * 6
        return run.records[0].positions.numpy()

    np.testing.assert_array_equal(run_steps(True), run_steps(False))


@pytest.mark.parametrize("joint", [False, True])
def test_short_budgets_keep_one_terminal_search(joint: bool):
    sim = make(
        n=1, joint=joint, inner_rtol=1e-4, outer_speed=0.01, audit_contact_queues=True
    )
    run = sim.capture_run(record=6)
    for frames, sweeps in enumerate((1, 2, 5), start=1):
        run.set_iteration_budget(outer=sweeps, inner=10)
        assert not run.launch(2).result()["error"]
        (report,) = sim.execution_report()
        assert _terminal(report)["checks"] == _anchor(report)["checks"] == 2 * frames
        if sweeps <= 2:
            assert _outer(report)["calls"] == 0
            assert _inner(report)["calls"] == (2 if sweeps == 1 else 6)
        else:
            assert _outer(report)["calls"] == 2
            assert 10 <= _inner(report)["calls"] <= 16


def test_acceptance_rebind_keeps_assembly_plan():
    sim = make(n=1, record_dat_stats=True)
    run = sim.capture_run(record=3)
    (owner,) = sim.execution.solvers
    plan = owner.assembly_plan
    original = owner.final_accept
    for ccd in (False, True, False):
        run.set_global_ccd(ccd)
        assert (owner.final_accept is original) == (not ccd)
        assert owner.assembly_plan is plan
        assert not run.launch(1).result()["error"]
        run.reset()
        if ccd:
            report = sim.dat_report()
            if "counts" not in report:
                raise KeyError("counts")
            assert report["counts"][0]["calls"] == 0


def test_single_step_uses_the_same_graph_and_reacquires_coverage():
    sim = make(n=1, audit_contact_queues=True)
    sim.enable_graph()
    q = sim.world.positions()
    v = np.zeros_like(q)
    for shift in (0.0, 0.2, 0.0):
        sim.world.set_kinematics(q + np.float32(shift), v)
        sim.step()
    (report,) = sim.execution_report()
    assert _anchor(report)["checks"] == 3
    assert _anchor(report)["misses"] == 1
    assert _terminal(report)["checks"] == 3


def test_local_bvh_moving_target():
    # Two disconnected sheets. Translate outside the shared template and seed
    # the row cache before moving only the upper sheet towards stationary queries.
    from enjade.core.layout.mesh import grid

    a, fa = grid((-0.06, -0.06, 0.2), 13, 0.12, alternating=False)
    b, fb = grid((-0.014, -0.014, 0.24), 4, 0.03, alternating=False)
    q = np.vstack((a.numpy(), b.numpy()))
    faces = np.vstack((fa.numpy(), fb.numpy() + len(a)))
    model = SceneCfg(
        fem=MeshCfg(positions=q, triangles=faces, collision_thickness=0.0005)
    ).to_model()
    model.contact.capacity = 8192
    solver = SolverSettings(
        inner=10, hybrid_dat_coordinates="auto", audit_contact_queues=True
    )
    sim = Simulation(
        model,
        cfg=SimulationCfg(dt=1 / 120, sweeps=5, solver=solver),
        cache_capacity=8192,
        cache_slack=0.001,
    )
    sim.enable_graph()
    q[:, 0] += 0.2
    counts: list[list[int]] = []
    for gap in (0.04, 0.04, 0.0016, 0.0016, 0.04):
        q[len(a) :, 2] = np.float32(0.2 + gap)
        sim.world.set_kinematics(q, np.zeros_like(q))
        sim.step()
        (report,) = sim.execution_report()
        _assert_candidates(report)
        counts.append([row[0] for row in _anchor_keys(report)])
    # New contacts have to appear even on stationary queries.
    deltas = np.diff(counts, axis=0)
    assert (deltas[1] > deltas[0]).all()
    assert _anchor(report)["misses"] == 5
    for row in _anchor_local(report):
        assert row["reused"] and row["rebuilt"]


def test_incremental_rows_during_cloth_motion():
    # Keep two layers within the candidate margin while applying different
    # displacements. Both VT and EE have to exercise the incremental path.
    from enjade.core.layout.mesh import grid

    a, f = grid((-0.06, -0.06, 0.2), 13, 0.12, alternating=False)
    q = a.numpy()
    faces = f.numpy()
    x = np.vstack((q, q + np.array([0.0002, 0.0002, 0.0017], dtype=np.float32)))
    model = SceneCfg(
        fem=MeshCfg(
            positions=x,
            triangles=np.vstack((faces, faces + len(q))),
            collision_thickness=0.0005,
        )
    ).to_model()
    model.contact.capacity = 32768
    options = SolverSettings(
        inner=10, hybrid_dat_coordinates="auto", audit_contact_queues=True
    )
    sim = Simulation(
        model,
        cfg=SimulationCfg(dt=1 / 120, sweeps=5, solver=options, gravity=(0, 0, 0)),
        cache_capacity=32768,
        cache_slack=0.0002,
    )
    sim.enable_graph()
    v = np.zeros_like(x)
    # Repeat the same start to exercise reuse, then move only part of the
    # upper layer so the old certificate cannot suppress a new pair.
    for speed in (0.1, 0.1, -0.1, -0.1):
        v[len(q) : len(q) + 10, 0] = speed
        sim.world.set_kinematics(x, v)
        sim.step()
    (report,) = sim.execution_report()
    assert _cache(report)[1] > 0
    assert len(_incremental_keys(report)) == 2
    for native, cached, errors in _incremental_keys(report):
        assert native == cached > 0 and errors == 0
    for row in _incremental_local(report):
        assert row["reused"] and row["rebuilt"], report


def test_grid_edge_prefix_and_slot_width():
    from enjade.core.budget import MeshBudget
    from enjade.core.search import grid_plan, grid_words

    # Morton order need not coincide with either node IDs or primitive IDs.
    n = 101
    rng = np.random.default_rng(42)
    ids = rng.permutation(n)
    own = np.arange(n) * 2 + 1
    own[32:65] = own[32:65][::-1]
    nodes = np.column_stack((own, ids, np.zeros((n, 2), np.int32)))
    items = np.zeros((n, 4), np.int32)
    items[:, 3] = 1
    plan = np.column_stack((ids, own)).astype(np.int32)
    packed, *_ = grid_plan(
        nodes,
        items,
        plan,
        np.zeros((1, 3), dtype=np.float32),
        0,
        1,
        MeshBudget(16, 1536, 1),
        0.001,
    )
    first = packed.numpy()[ids, 2]
    for i, start in enumerate(first):
        eligible = np.flatnonzero(own > own[i])
        assert start == (int(eligible[0]) if len(eligible) else n) // 32
    assert not items[:, 2].any()
    for count, words in [(65536, 32), (65537, 64)]:
        assert grid_words(count, 64) - grid_words(count, 0) == 64 * (1 + words)


def _override_grid_cell(
    monkeypatch: MonkeyPatch, cell: float, *, query_warps: int | None = None
):
    from enjade.core import search

    original = search.grid_plan

    def plan(
        nodes: NDArray[np.int32],
        items: NDArray[np.int32],
        q: NDArray[np.int32],
        positions: NDArray[np.float32],
        pairs: int | None,
        kind: int,
        budget: MeshBudget,
        slack: float,
    ) -> tuple[Tensor, Tensor, Tensor, int, float, int]:
        out_items, queries, order, _, _, warps = original(
            nodes, items, q, positions, pairs, kind, budget, slack
        )
        return out_items, queries, order, 64, cell, query_warps or warps

    monkeypatch.setattr(search, "grid_plan", plan)


def _grid_layers(n: int = 33):
    from enjade.core.layout.mesh import grid

    half = 0.005 * (n - 1)
    a, fa = grid((-half, -half, 0.2), n, 2 * half, alternating=False)
    b, fb = grid((-0.014, -0.014, 0.24), 4, 0.03, alternating=False)
    q = np.vstack((a.numpy(), b.numpy()))
    model = SceneCfg(
        fem=MeshCfg(
            positions=q,
            triangles=np.vstack((fa.numpy(), fb.numpy() + len(a))),
            collision_thickness=0.0005,
        )
    ).to_model()
    model.contact.capacity = 65536
    return model, q, len(a)


def _audited_grid(model: Model, *, cache_slack: float):
    settings = SolverSettings(
        inner=10, hybrid_dat_coordinates="auto", audit_contact_queues=True
    )
    return Simulation(
        model,
        num_envs=2,
        batch_execution="concurrent",
        cfg=SimulationCfg(dt=1 / 120, sweeps=5, gravity=(0, 0, 0), solver=settings),
        cache_capacity=65536,
        cache_slack=cache_slack,
    )


def test_grid_capture_needs_no_bvh_parents():
    model, _, _ = _grid_layers()
    sim = Simulation(
        model,
        cfg=SimulationCfg(dt=1 / 120, sweeps=5),
        cache_capacity=65536,
        cache_slack=0.001,
    )
    sim.enable_graph()
    schedule = sim.world.contact_schedule
    if schedule is None:
        raise ValueError("Expected contact schedule")
    assert schedule.anchor_grid
    for stage in schedule.stages.values():
        assert all(not hasattr(tree, "Parents") for tree in stage.trees)
    sim.step()


def test_grid_independent_envelopes():
    model, q, split = _grid_layers()
    sim = _audited_grid(model, cache_slack=0.001)
    sim.enable_graph()
    moved = q.copy()
    moved[:, 0] += 0.2
    moved[split:, 2] = 0.2016
    closing = np.zeros_like(q)
    closing[split:, 2] = -0.04
    # Only one world leaves the shared envelope. Exchange roles on replay.
    for i in (0, 1):
        for j, world in enumerate(sim.worlds):
            world.set_kinematics(
                moved if i == j else q, closing if i == j else np.zeros_like(q)
            )
        sim.step()
        reports = sim.execution_report()
        for j, report in enumerate(reports):
            assert _route(report) == "guarded-grid"
            assert _anchor(report)["misses"] == int(j <= i)
            _assert_candidates(report)
        if not i:
            assert all(
                a[0] > b[0]
                for a, b in zip(_anchor_keys(reports[0]), _anchor_keys(reports[1]))
            )


@pytest.mark.parametrize(
    "cell,warps",
    [(1.0, None), (1e-4, None), (1e-11, None), *((0.014, w) for w in (1, 2, 4, 8))],
)
def test_grid_bin_coverage(
    monkeypatch: pytest.MonkeyPatch, cell: float, warps: int | None
):
    # Cover overflow, wide queries and striped probes of partially filled bins.
    _override_grid_cell(monkeypatch, cell, query_warps=warps)
    model, q, split = _grid_layers()
    solver = SolverSettings(
        inner=10, hybrid_dat_coordinates="auto", audit_contact_queues=True
    )
    sim = Simulation(
        model,
        cfg=SimulationCfg(dt=1 / 120, sweeps=5, solver=solver),
        cache_capacity=65536,
        cache_slack=0.001,
    )
    sim.enable_graph()
    q[:, 0] += 0.2
    q[split:, 2] = 0.2016
    sim.world.set_kinematics(q, np.zeros_like(q))
    sim.step()
    (report,) = sim.execution_report()
    assert _route(report) == "guarded-grid"
    assert _anchor(report)["misses"] == 1
    _assert_candidates(report)
    assert all(row[0] for row in _anchor_keys(report))


@pytest.mark.parametrize("cell,n", [(None, 33), (1e-4, 33), (1.0, 33), (None, 129)])
def test_live_grid_dirty_edge_ownership(
    monkeypatch: pytest.MonkeyPatch, cell: float | None, n: int
):
    # Distant copies exceed the shared table budget. Exercise bins, wide and spill.
    if cell is not None:
        _override_grid_cell(monkeypatch, cell)
    # The larger mesh puts edge leaf indices in the upper half of uint16.
    model, q, split = _grid_layers(n)
    q[split:, 2] = 0.2014
    sim = _audited_grid(model, cache_slack=0.0002)
    poses = [q, q + np.array([1.0, 1.0, 0.0], dtype=np.float32)]
    for world, x in zip(sim.worlds, poses, strict=True):
        world.set_kinematics(x, np.zeros_like(x))
    sim.enable_graph()
    # The small patch moves alone, then the lower sheet, then both.
    for bottom, top in [(0.0, 0.1), (-0.1, 0.0), (-0.1, 0.1)]:
        v = np.zeros_like(q)
        v[:split, 0], v[split:, 0] = bottom, top
        for world, x in zip(sim.worlds, poses, strict=True):
            world.set_kinematics(x, v)
        sim.step()
        for report in sim.execution_report():
            assert _route(report) == "live-grid"
            _assert_candidates(report, require_pairs=True)


@pytest.mark.parametrize(
    "joint,mode",
    [
        (False, "fixed"),
        (False, "adaptive"),
        (False, "refinement"),
        (True, "fixed"),
        (True, "adaptive"),
    ],
)
def test_mesh_assembly_overlap_matches_serial(
    monkeypatch: pytest.MonkeyPatch, joint: bool, mode: str
):
    from enjade.backend import runtime as gpu

    def run():
        if mode == "adaptive":
            sim = make(joint=joint, refinement=False, inner_rtol=1e-4, outer_speed=0.01)
        else:
            sim = make(joint=joint, refinement=mode == "refinement")
        assert all(s.overlap_bulk for s in sim.execution.solvers)
        trajectory = replay(sim, True)
        return trajectory, sim.execution_report()

    def serial(left: Callable[[], object], right: Callable[[], object]) -> None:
        left()
        right()

    trajectory, counters = run()
    monkeypatch.setattr(gpu, "independent", serial)
    expected, reference = run()
    np.testing.assert_array_equal(trajectory, expected)
    assert counters == reference


def test_resident_joint_sweeps_match_split(monkeypatch: pytest.MonkeyPatch):
    from enjade.solver.hybrid_dat.joint_dat import JointBlockStep

    bindings: list[int] = []
    original = JointBlockStep.bind_resident

    def bind(self: JointBlockStep, jobs: int) -> None:
        bindings.append(jobs)
        original(self, jobs)

    monkeypatch.setattr(JointBlockStep, "bind_resident", bind)
    resident = replay(make(joint=True), False)
    assert bindings

    def split(self: JointBlockStep, jobs: int) -> None:
        self.initialize_propagation(self.rounds)

    monkeypatch.setattr(JointBlockStep, "bind_resident", split)
    np.testing.assert_array_equal(resident, replay(make(joint=True), False))


def test_guard_rechecks_wrapped_tiles_and_recovers():
    model, q, split = _grid_layers()
    sim = Simulation(
        model,
        cfg=SimulationCfg(
            dt=1 / 120,
            sweeps=5,
            gravity=(0, 0, 0),
            solver=SolverSettings(
                inner=10, hybrid_dat_coordinates="auto", audit_contact_queues=True
            ),
        ),
        cache_capacity=65536,
        cache_slack=0.001,
    )
    sim.enable_graph()
    # First miss in the partial last tile, then in the first tile. A test
    # that neglected the wrapped prefix would report a spurious hit.
    for index in (split, split, 0, 0, None):
        x = q.copy()
        if index is not None:
            x[index, 2] += 0.002
        sim.world.set_kinematics(x, np.zeros_like(q))
        sim.step()
    (report,) = sim.execution_report()
    assert _anchor(report)["checks"] == 5
    assert _anchor(report)["misses"] == 4
    assert _anchor(report)["first_tile_rejects"] == 2
    _assert_candidates(report)


def test_concurrent_cached_page_grids_swap():
    from enjade.core.layout.mesh import grid

    # Identical topology and one capture. The two worlds exchange a stack
    # and separated sheets without changing the timestep or solver.
    points, faces = grid((-0.04, -0.04, 0.2), 9, 0.08, alternating=False)
    layer = points.numpy()
    sheets = 5
    triangles = np.vstack([faces.numpy() + i * len(layer) for i in range(sheets)])

    def stacked(gap: float):
        return np.vstack(
            [layer + np.array([0, 0, gap * i], np.float32) for i in range(sheets)]
        )

    poses = [stacked(0.02), stacked(0.0016)]
    model = SceneCfg(
        fem=MeshCfg(positions=poses[0], triangles=triangles, collision_thickness=0.0005)
    ).to_model()
    model.contact.capacity = 65536
    solver = SolverSettings(
        inner=10, hybrid_dat_coordinates="auto", audit_contact_queues=True
    )
    sim = Simulation(
        model,
        num_envs=2,
        batch_execution="concurrent",
        cfg=SimulationCfg(dt=1 / 120, sweeps=5, gravity=(0, 0, 0), solver=solver),
        cache_capacity=131072,
        cache_slack=0.002,
    )
    sim.enable_graph()
    previous = [0, 0]
    for order in ((0, 1), (1, 0)):
        for w, index in zip(sim.worlds, order, strict=True):
            w.set_kinematics(poses[index], np.zeros_like(poses[index]))
        sim.step()
        for i, report in enumerate(sim.execution_report()):
            stats = _page_grids(report)
            assert stats["blocks"][0] < stats["blocks"][1] == report.get("grid")
            assert _cache(report)[0] > 0
            assert (stats["dense_reuse"] > previous[i]) == bool(order[i]), report
            previous[i] = stats["dense_reuse"]
            _assert_candidates(report)


@pytest.mark.parametrize("kind", [0, 1], ids=["vertex_triangle", "edge_edge"])
def test_capture_filters_only_rigid_self_and_excluded_pairs(kind: int):
    from enjade.core.fields.spec import Field
    from enjade.core.search import filter_rigid_pairs

    # The first body meets itself, an excluded body, an allowed body and cloth.
    owners = np.repeat([0, 1, 2, -1], 4)
    excluded = np.zeros((3, 3), np.int32)
    excluded[0, 1] = excluded[1, 0] = 1
    header = np.zeros(Field.body_collision_filter + 1, np.int32)
    header[Field.vertex_count] = len(owners)
    header[Field.vertex_body] = len(header)
    header[Field.body_count] = len(excluded)
    header[Field.body_collision_filter] = len(header) + len(owners)
    layout = np.concatenate((header, owners, excluded.ravel())).astype(np.int32)
    items = np.array(
        [[0, 1, 0], [2, 3, 1], [4, 5, 6], [8, 9, 10], [12, 13, 14]], np.int32
    )
    pairs = np.array([[0, 0, i, i] for i in range(1, 5)], np.int32)
    np.testing.assert_array_equal(
        filter_rigid_pairs(pairs, items, kind, layout), pairs[2:]
    )
    layout[Field.body_collision_filter] = 0
    np.testing.assert_array_equal(
        filter_rigid_pairs(pairs, items, kind, layout), pairs[1:]
    )


def test_box_rows_keep_body_sign_vertex_axis_order():
    from enjade.solver.hybrid_dat.spatial import box_rows

    counts = (3, 8, 5)
    owners = np.r_[np.full(7, -1), np.repeat(np.arange(len(counts)), counts)]
    expected = [
        (v, sign * axis)
        for body in range(len(counts))
        for sign in (1, -1)
        for v in np.flatnonzero(owners == body)
        for axis in (1, 2, 3)
    ]
    np.testing.assert_array_equal(box_rows(7, counts), expected)


def test_spatial_surface_lifetime(monkeypatch: pytest.MonkeyPatch):
    from unittest.mock import Mock

    from enjade.backend.aot.dispatch import solver_kernels
    from enjade.solver.hybrid_dat import spatial
    from enjade.solver.hybrid_dat.dat_joint import SpatialSourceRows

    calls = Mock(wraps=spatial.RowLaunch)
    monkeypatch.setattr(spatial, "RowLaunch", calls)
    sim = make(n=3, joint=True)
    pack = solver_kernels().hybrid_dat.joint_sources.kernel.spatial_pack_cached_velocity

    def bound_sources() -> list[SpatialSourceRows]:
        return [
            SpatialSourceRows._make(call.args[1 : 1 + len(SpatialSourceRows._fields)])
            for call in calls.call_args_list
            if call.args[0] is pack
        ]

    sources = bound_sources()
    first, second, third = sources
    assert first.box is second.box is third.box
    assert first.points is second.points is third.points
    for field in ("anchor", "trial", "modes", "caps", "joint_values", "mesh_ids"):
        assert len({getattr(source, field).data_ptr() for source in sources}) == 3
    assert len({s.contact_history.state.data_ptr() for s in sim.runtime_batches}) == 3
    assert not sim.preparation.spatial_surfaces

    sim.reset()
    current = bound_sources()[-3:]
    assert len(current) == 3 and all(
        source.points is current[-1].points for source in current
    )
    assert not sim.capture_run().launch(2).result()["error"]


def test_cloth_fb_preserves_plane_offset_and_private_world_buffers():
    sim = make(joint=True, slack=0.001, cloth_only_fb_offset=True)
    first, second = (solver.contact for solver in sim.execution.solvers)
    assert (
        first.integration.settings.data_ptr() != second.integration.settings.data_ptr()
    )
    assert not sim.capture_run().launch(2).result()["error"]
    for world in sim.worlds:
        table = world.plane_table.numpy(expected=np.float32)
        np.testing.assert_array_equal(table[:, 3], table[:, 7])
        np.testing.assert_allclose(table[:, 11], world.model.contact.radius)
    sim.reset()
    assert tuple(s.contact for s in sim.execution.solvers) == (first, second)
    assert not sim.capture_run().launch(2).result()["error"]


def test_device_windows_only_read_back_at_host_boundaries(
    monkeypatch: pytest.MonkeyPatch,
):
    from enjade.backend import runtime as gpu

    sim = make(
        n=3,
        joint=True,
        slack=0.001,
        audit_contact_queues=True,
        outer_speed=0.01,
        inner_rtol=1e-4,
    )
    run = sim.capture_run(record=4)
    producer = gpu.Stream()
    rt = gpu.cudart
    from cuda.bindings import runtime as cudart

    calls: list[object] = []
    memcpy, memcpy_async = rt.cudaMemcpy, rt.cudaMemcpyAsync
    stream_sync, device_sync = rt.cudaStreamSynchronize, rt.cudaDeviceSynchronize

    def trace_memcpy(
        dst: int, src: int, size: int, kind: cudart.cudaMemcpyKind
    ) -> tuple[cudart.cudaError_t]:
        calls.append(trace_memcpy)
        return memcpy(dst, src, size, kind)

    def trace_async(
        dst: int,
        src: int,
        size: int,
        kind: cudart.cudaMemcpyKind,
        stream: int | cudart.cudaStream_t,
    ) -> tuple[cudart.cudaError_t]:
        calls.append(trace_async)
        return memcpy_async(dst, src, size, kind, stream)

    def trace_stream(stream: int | cudart.cudaStream_t) -> tuple[cudart.cudaError_t]:
        calls.append(trace_stream)
        return stream_sync(stream)

    def trace_device() -> tuple[cudart.cudaError_t]:
        calls.append(trace_device)
        return device_sync()

    monkeypatch.setattr(rt, "cudaMemcpy", trace_memcpy)
    monkeypatch.setattr(rt, "cudaMemcpyAsync", trace_async)
    monkeypatch.setattr(rt, "cudaStreamSynchronize", trace_stream)
    monkeypatch.setattr(rt, "cudaDeviceSynchronize", trace_device)
    driver_sync = gpu.CudaStream.synchronize

    def trace_sync(driver: gpu.CudaStream) -> None:
        calls.append(driver_sync)
        return driver_sync(driver)

    monkeypatch.setattr(gpu.CudaStream, "synchronize", trace_sync)
    with gpu.stream(producer):
        run.launch([1, 0, 2])
        run.launch(2)
    assert calls == []

    result = run.result()
    assert calls == [rt.cudaMemcpyAsync, driver_sync]
    assert result["error"] == 0
    if "worlds" not in result:
        raise ValueError("Expected independent run clocks")
    assert [world["completed"] for world in result["worlds"]] == [3, 2, 4]
    calls.clear()
    reports = sim.execution_report()
    assert calls == [rt.cudaMemcpyAsync, driver_sync]
    assert [_outer(report)["calls"] for report in reports] == [3, 2, 4]
    for report in reports:
        _assert_candidates(report)


def test_step_reads_all_status_rows_and_rejects_failure(
    monkeypatch: pytest.MonkeyPatch,
):
    from enjade.backend import runtime as gpu

    sim = make(n=3)
    sim.enable_graph()
    sim.step()
    # Simulate a failure in just the middle world after the step cleared stale errors.
    sim.worlds[0].count[2:3].fill_(2)
    monkeypatch.setattr(
        sim.graph,
        "replay",
        lambda: sim.runtime_batches[1].integration.status[:, 2:].fill_(1),
    )
    reads: list[tuple[int, ...]] = []
    export = gpu.Tensor.numpy

    def record(tensor: Tensor):
        reads.append(tensor.shape)
        return export(tensor)

    monkeypatch.setattr(gpu.Tensor, "numpy", record)
    with pytest.raises(RuntimeError, match="Contact/candidate"):
        sim.step()
    assert reads == [(3, 3)]
    assert sim.failed and sim.time == sim.dt


@pytest.mark.parametrize("sweeps", [3, 4, 5])
def test_first_response_runs_once_in_fixed_graph(sweeps: int):
    from enjade.backend import runtime as gpu

    sim = make(n=1)
    sim.sweeps = sweeps
    contact = sim.execution.solvers[0].contact
    seen = gpu.zeros(3, dtype=gpu.int32)

    def first():
        seen[1:2].copy_(seen[:1])
        seen[:1].fill_(1)

    def regular():
        seen[2:].copy_(seen[:1])

    for i, marker in enumerate((regular, first)):
        contact.response_calls[i] += (marker,)
    sim.enable_graph()
    sim.step()
    np.testing.assert_array_equal(seen.numpy(), [1, 0, 1])


def test_mpm_reset_and_failed_rebind_preserve_embedding(
    monkeypatch: pytest.MonkeyPatch,
):
    from enjade.domains.mpm.particles import MPMAlgo, MPMClay, MPMSettings
    from enjade.execution.scheduler.execution import Execution

    settings = MPMSettings(
        nodes=8, spacing=0.1, gravity=(0, 0, 0), sweeps=2, boundary=1
    )
    particles = MPMAlgo(
        [[0.35, 0.35, 0.35]], [0.001], material=MPMClay(density=1000), settings=settings
    )
    model = _compile.mesh([], mpm=particles)
    cfg = SimulationCfg(
        dt=settings.dt,
        gravity=settings.gravity,
        sweeps=settings.sweeps,
        solver=SolverSettings(residual_forwarding=False),
    )
    sim = Simulation(model, cfg=cfg)
    particles = sim.mpm
    if particles is None:
        raise ValueError("Expected MPM state")
    original = particles.embedding_state.positions

    def fail(*args: object) -> None:
        raise RuntimeError("injected MPM failure")

    with monkeypatch.context() as patch:
        patch.setattr(Execution, "bind", fail)
        sim.reset()
        sim.solver_options.inner += 1
        assert sim.execution.solvers[0].pcg.inner == cfg.solver.inner + 1
        with pytest.raises(RuntimeError, match="injected MPM failure"):
            sim.solver_options.residual_forwarding = True
    assert particles.embedding_state.positions is original
    sim.step()


def test_reset_preserves_peer_adaptive_counters():
    sim = make(inner_rtol=1e-4, outer_speed=0.01, audit_contact_queues=True)
    sim.enable_graph()
    sim.step()
    sim.step()
    before = sim.execution_report()
    sim.reset([1])
    after = sim.execution_report()
    assert after[0] == before[0]
    assert _outer(after[1])["calls"] == 0
    sim.step()
    first, second = sim.execution_report()
    assert _outer(first)["calls"] == 3 and _outer(second)["calls"] == 1
    _assert_candidates(first)
    _assert_candidates(second)


def test_material_changes_require_rebuild_on_every_execution_path():
    sim = make()
    peer = sim.worlds[1]
    peer.update_material(tri_materials=peer.model.data.tri_materials, stiffness_scale=8)
    for attempt in (sim.step, sim.capture_run, sim.enable_graph):
        with pytest.raises(RuntimeError, match="material"):
            attempt()
    assert sim.device_run is sim.graph is None
    sim.reset()
    assert not sim.capture_run().launch(1).result()["error"]


def test_failed_capture_keeps_coarse_switch_consistent(monkeypatch: pytest.MonkeyPatch):
    sim = make(coarse_modes=5)
    run = sim.capture_run()
    sim.set_coarse_correction(False)
    with monkeypatch.context() as patch:

        def fail():
            raise RuntimeError("injected capture failure")

        patch.setattr(run, "capture_frames", fail)
        with pytest.raises(RuntimeError, match="injected"):
            sim.set_coarse_correction(True)
    assert all(s.pcg.correction is None for s in sim.execution.solvers)
    assert not run.launch(1).result()["error"]
    sim.set_coarse_correction(True)
    assert all(s.pcg.correction is s.pcg.coarse for s in sim.execution.solvers)
    assert not run.launch(1).result()["error"]


def test_live_graph_configuration_and_stream_handoff():
    from enjade.backend import runtime as gpu

    sim = make(coarse_modes=5)
    sim.set_coarse_correction(False)
    sim.solver_options.inner = 9
    assert all(s.pcg.correction is None for s in sim.execution.solvers)
    sim.enable_graph()
    run = sim.capture_run()
    assert sim.graph is None
    from operator import methodcaller

    for owner, name in ((sim, "set_coarse_correction"), (run, "set_global_ccd")):
        with pytest.raises(ValueError, match="boolean"):
            methodcaller(name, "False")(owner)
    producer = gpu.Stream()
    with gpu.stream(producer):
        sim.set_coarse_correction(True)
        run.set_iteration_budget(outer=4, inner=6)
        run.set_global_ccd(True)
    assert run.previous_stream is producer
    assert all(opt.inner == 6 for opt in sim.execution.settings.values())
    assert not run.launch(2).result()["error"]


def test_masked_reset_rebuilds_live_mesh_contacts_and_keeps_peer():
    model, q, split = _grid_layers()
    sim = _audited_grid(model, cache_slack=0.001)
    run = sim.capture_run()
    sheet, peer = sim.worlds
    moved = q.copy()
    moved[split:, 2] = 0.2011
    closing = np.zeros_like(q)
    closing[split:, 2] = -0.04
    for world in sim.worlds:
        world.set_kinematics(moved, closing)
    assert not run.launch(1).result()["error"]
    expected = sheet.positions()
    count = len(sheet.contact_snapshot()["ids"])
    assert count > 0
    other_positions = peer.positions()
    other_contacts = peer.contact_snapshot()
    done = run.reset_mask
    if sheet.contact_history is None:
        raise ValueError("Expected contact history")
    done.copy_([True, False])
    for _ in range(2):
        status = run.reset(mask=done).result()
        if "worlds" not in status:
            raise ValueError("Expected independent run clocks")
        assert [w["completed"] for w in status["worlds"]] == [0, 1]
        assert not sheet.contact_history.control.numpy().any()
        assert sheet.contact_history.free_count.item() == sheet.cap
        assert not len(sheet.contact_snapshot()["ids"])
        np.testing.assert_array_equal(sheet.positions(), q)
        sheet.set_kinematics(moved, closing)
        assert not run.launch([1, 0]).result()["error"]
        assert len(sheet.contact_snapshot()["ids"]) == count
        np.testing.assert_allclose(
            np.asarray(sheet.positions(), dtype=np.float32),
            np.asarray(expected, dtype=np.float32),
            atol=1e-6,
            rtol=0,
        )
        np.testing.assert_array_equal(peer.positions(), other_positions)
        for name, values in peer.contact_snapshot().items():
            np.testing.assert_array_equal(values, other_contacts[name])
        for report in sim.execution_report():
            _assert_candidates(report)


def test_fluid_budget_bounds_links_by_grid_and_face_count():
    from dataclasses import replace

    from enjade import STFLIPSettings
    from enjade.core.budget import MeshBudget

    settings = STFLIPSettings((0.2, 0.16, 0.12), 0.002, 0.01, 0.005, 0.001)
    storage = MeshBudget.fluid_storage
    grid, cells, links, tiles, order = storage(settings, 300, 2)
    assert grid == (22, 18, 14) and cells == 22 * 18 * 14
    assert links == 2 * cells and tiles == 1 + 2 * 3 * 5 * 4 and order == 0
    assert storage(settings, 300, 0)[2] == 1
    assert storage(replace(settings, link_capacity=10), 300, 2)[2] == 10
    with pytest.raises(ValueError, match="int32"):
        storage(replace(settings, spacing=1e-6), 300, 2)
    with pytest.raises(ValueError, match="int32"):
        storage(
            replace(settings, box=(1.0,) * 3, spacing=1 / 432, sparse=False), 300, 0
        )


@pytest.mark.parametrize("obstacle", ["rotating", "tet"])
@pytest.mark.parametrize("limited", [False, True])
def test_grid_embedding_uses_shared_mesh_queues(
    obstacle: str, limited: bool, monkeypatch: pytest.MonkeyPatch
):
    if limited:
        from enjade.core.budget import MeshBudget

        monkeypatch.setattr(MeshBudget, "share", property(lambda self: 1))
    # Cover the initial external gap so the cache has cross-domain work before impact.
    m, sim = mpm_scenes.local_scene(
        True, obstacle=obstacle, elastic=True, sweeps=5, cache_slack=0.004
    )
    sim.solver_options.audit_contact_queues = True
    sim.enable_graph()
    for frame in range(1, 5):
        if obstacle == "rotating":
            angle = 0.30 * frame / 4
            sim.world.set_body_target(
                "slab",
                [0.30, 0.24, 0.17 + 0.003 * frame],
                [np.cos(angle), 0, np.sin(angle), 0],
            )
        sim.step()
    m.check()
    (report,) = sim.execution_report()
    _assert_candidates(report)
    assert sum(_cache(report)) == 16
    ids = np.asarray(sim.world.contact_snapshot()["ids"], dtype=np.int32)
    assert len(ids) and np.all((ids >= m.fem_offset).any(axis=1))
    for rows in (
        _anchor_keys(report),
        _incremental_keys(report),
        _terminal_keys(report),
    ):
        assert sum(row[0] for row in rows) > 0


def test_mpm_fem_adaptive_frame_uses_full_lift():
    m, sim = mpm_scenes.tet(sweeps=5)
    sim.solver_options.outer_speed = 1e-4
    sim.solver_options.inner_rtol = 1e-5
    sim.solver_options.audit_contact_queues = True
    run = sim.capture_run()
    assert not run.launch(5).result()["error"]
    m.check()
    (report,) = sim.execution_report()
    assert _outer(report)["calls"] == 5
    assert _outer(report)["updates"] == _inner(report)["calls"]
    _assert_candidates(report)
