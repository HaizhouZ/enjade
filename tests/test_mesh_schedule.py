"""Fixed-budget and adaptive checks of the production mesh scheduler."""

import numpy as np
import pytest

from enjade import Simulation, SimulationCfg, SolverSettings
from enjade.model.scene import cloth


def _articulated(model, scale=1.0):
    from solver_helpers import box

    from enjade.model.joints import JointModel

    bodies = [box(center=(-0.04, 0, 0.16)), box(center=(0.04, 0, 0.16), angular=(0, 0, 0.2))]
    bodies[0].points *= scale
    return model.with_bodies(bodies).with_joints(
        [JointModel(0, 1, "revolute", parent_position=[0.04, 0, 0], child_position=[-0.04, 0, 0])]
    )


def make(n=2, joint=False, slack=None, **options):
    model = cloth(9, size=0.4, height=0.1)
    settings = SolverSettings(inner=10, linesearch=True, hybrid_dat_coordinates="auto", **options)
    if joint:
        model = _articulated(model)
        settings = SolverSettings.mesh_hybrid(record_dat_stats=True, **options)
    model.contact.capacity = 4096
    sim = Simulation(
        model,
        num_envs=n,
        cfg=SimulationCfg(dt=1 / 120, sweeps=5, solver=settings),
        cache_slack=slack,
        cache_capacity=8192,
    )
    for i, w in enumerate(sim.worlds):
        w.velocity[:81, 2].fill_(-0.1 * i)
    return sim


def _assert_candidates(report, *, require_pairs=False):
    for key in ("anchor_keys", "incremental_keys", "terminal_keys"):
        for native, scheduled, errors in report[key]:
            assert native == scheduled and errors == 0, (key, report)
            if require_pairs:
                assert native > 0, (key, report)


def replay(sim, refill):
    run = sim.capture_run(record=12)
    assert run.independent
    if refill:
        status = run.launch([5, 0]).result()
        assert [w["completed"] for w in status["worlds"]] == [5, 0]
        run.launch([7, 12])
    else:
        run.launch(12)
    out = run.result()
    assert out["completed"] == 12 and not out["error"]
    return np.stack([r.positions.numpy() for r in run.records])


@pytest.mark.parametrize("joint", [False, True])
@pytest.mark.parametrize("slack", [0.0, 0.001])
def test_forced_and_incremental_search(joint, slack):
    ref = replay(make(joint=joint, slack=slack), False)
    sim = make(joint=joint, slack=slack, audit_contact_queues=True)
    np.testing.assert_array_equal(replay(sim, True), ref)
    for report in sim.execution_report():
        _assert_candidates(report)
        assert sum(report["cache"]) == 48
        if slack:
            assert "incremental_local" in report
            assert report["anchor"]["checks"] == 12
            assert report["terminal"]["checks"] == 12
        else:
            assert report["route"] == "traversal"


@pytest.mark.parametrize("joint", [False, True])
def test_adaptive_combined_and_budget_rebind(joint):
    def run_steps(audit):
        sim = make(n=1, joint=joint, outer_speed=0.01, inner_rtol=1e-4, audit_contact_queues=audit)
        run = sim.capture_run(record=13)
        run.launch(6).result()
        run.set_iteration_budget(outer=4, inner=7)
        out = run.launch(7).result()
        assert out["completed"] == 13 and not out["error"]
        (report,) = sim.execution_report()
        assert report["outer"]["calls"] == 13
        assert 26 <= report["outer"]["updates"] == report["inner"]["calls"] <= 58
        assert report["inner"]["updates"] <= 6 * 5 * 9 + 7 * 4 * 6
        return run.records[0].positions.numpy()

    np.testing.assert_array_equal(run_steps(True), run_steps(False))


@pytest.mark.parametrize("joint", [False, True])
def test_short_budgets_keep_one_terminal_search(joint):
    sim = make(n=1, joint=joint, inner_rtol=1e-4, outer_speed=0.01, audit_contact_queues=True)
    run = sim.capture_run(record=6)
    for frames, sweeps in enumerate((1, 2, 5), start=1):
        run.set_iteration_budget(outer=sweeps, inner=10)
        assert not run.launch(2).result()["error"]
        (report,) = sim.execution_report()
        assert report["terminal"]["checks"] == report["anchor"]["checks"] == 2 * frames
        if sweeps <= 2:
            assert report["outer"]["calls"] == 0
            assert report["inner"]["calls"] == (2 if sweeps == 1 else 6)
        else:
            assert report["outer"]["calls"] == 2
            assert 10 <= report["inner"]["calls"] <= 16


def test_acceptance_rebind_keeps_assembly_plan():
    sim = make(n=1)
    run = sim.capture_run(record=3)
    (owner,) = sim._solvers
    plan = owner.assembly_plan
    original = owner.final_accept
    for ccd in (False, True, False):
        run.set_global_ccd(ccd)
        assert (owner.final_accept is original) == (not ccd)
        assert owner.assembly_plan is plan
        assert not run.launch(1).result()["error"]


def test_single_step_uses_the_same_graph_and_reacquires_coverage():
    sim = make(n=1, audit_contact_queues=True)
    sim.enable_graph()
    q = sim.world.positions()
    v = np.zeros_like(q)
    for shift in (0.0, 0.2, 0.0):
        sim.world.set_kinematics(q + np.float32(shift), v)
        sim.step()
    (report,) = sim.execution_report()
    assert report["anchor"]["checks"] == 3
    assert report["anchor"]["misses"] == 1
    assert report["terminal"]["checks"] == 3


def test_settings_validation():
    for kwargs in (
        {"inner_rtol": 1.0},
        {"outer_speed": float("nan")},
        {"inner_rtol": True},
        {"outer_speed": -1},
        {"audit_contact_queues": 1},
    ):
        with pytest.raises(ValueError):
            SolverSettings(**kwargs)
    with pytest.raises(TypeError):
        SolverSettings(accelerate=False)


def test_local_bvh_moving_target():
    # Two disconnected sheets. Translate outside the shared template and seed
    # the row cache before moving only the upper sheet towards stationary queries.
    from enjade.model.mesh import grid
    from enjade.model.scene import Model

    a, fa = grid((-0.06, -0.06, 0.2), 13, 0.12, alternating=False)
    b, fb = grid((-0.014, -0.014, 0.24), 4, 0.03, alternating=False)
    q = np.vstack((a.numpy(), b.numpy()))
    faces = np.vstack((fa.numpy(), fb.numpy() + len(a)))
    model = Model.mesh(q, faces, collision_thickness=0.0005)
    model.contact.capacity = 8192
    solver = SolverSettings(inner=10, hybrid_dat_coordinates="auto", audit_contact_queues=True)
    sim = Simulation(
        model, cfg=SimulationCfg(dt=1 / 120, sweeps=5, solver=solver), cache_capacity=8192, cache_slack=0.001
    )
    sim.enable_graph()
    q[:, 0] += 0.2
    counts = []
    for gap in (0.04, 0.04, 0.0016, 0.0016, 0.04):
        q[len(a) :, 2] = np.float32(0.2 + gap)
        sim.world.set_kinematics(q, np.zeros_like(q))
        sim.step()
        (report,) = sim.execution_report()
        _assert_candidates(report)
        counts.append([row[0] for row in report["anchor_keys"]])
    # New contacts have to appear even on stationary queries.
    deltas = np.diff(counts, axis=0)
    assert (deltas[1] > deltas[0]).all()
    assert report["anchor"]["misses"] == 5
    for row in report["anchor_local"]:
        assert row["reused"] and row["rebuilt"]


def test_incremental_rows_during_cloth_motion():
    # Keep two layers within the candidate margin while applying different
    # displacements. Both VT and EE have to exercise the incremental path.
    from enjade.model.mesh import grid
    from enjade.model.scene import Model

    a, f = grid((-0.06, -0.06, 0.2), 13, 0.12, alternating=False)
    q = a.numpy()
    faces = f.numpy()
    x = np.vstack((q, q + np.array([0.0002, 0.0002, 0.0017], dtype=np.float32)))
    model = Model.mesh(x, np.vstack((faces, faces + len(q))), collision_thickness=0.0005)
    model.contact.capacity = 32768
    options = SolverSettings(inner=10, hybrid_dat_coordinates="auto", audit_contact_queues=True)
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
    assert report["cache"][1] > 0
    assert len(report["incremental_keys"]) == 2
    for native, cached, errors in report["incremental_keys"]:
        assert native == cached > 0 and errors == 0
    for row in report["incremental_local"]:
        assert row["reused"] and row["rebuilt"], report


def test_grid_edge_prefix_and_slot_width():
    from enjade.solver._schedule.policy import MeshBudget
    from enjade.solver._schedule.search import _grid_words, grid_plan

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
    packed, *_ = grid_plan(nodes, items, plan, np.zeros((1, 3)), 0, 1, MeshBudget(16, 1536, 1), 0.001)
    first = packed.numpy()[ids, 2]
    for i, start in enumerate(first):
        eligible = np.flatnonzero(own > own[i])
        assert start == (int(eligible[0]) if len(eligible) else n) // 32
    assert not items[:, 2].any()
    for count, words in [(65536, 32), (65537, 64)]:
        assert _grid_words(count, 64) - _grid_words(count, 0) == 64 * (1 + words)


def _override_grid_cell(monkeypatch, cell, *, query_warps=None):
    from enjade.solver._schedule import search

    original = search.grid_plan

    def plan(*args):
        items, queries, order, _, _, warps = original(*args)
        return items, queries, order, 64, cell, query_warps or warps

    monkeypatch.setattr(search, "grid_plan", plan)


def _grid_layers():
    from enjade.model.mesh import grid
    from enjade.model.scene import Model

    a, fa = grid((-0.16, -0.16, 0.2), 33, 0.32, alternating=False)
    b, fb = grid((-0.014, -0.014, 0.24), 4, 0.03, alternating=False)
    q = np.vstack((a.numpy(), b.numpy()))
    model = Model.mesh(q, np.vstack((fa.numpy(), fb.numpy() + len(a))), collision_thickness=0.0005)
    model.contact.capacity = 65536
    return model, q, len(a)


def _audited_grid(model, *, cache_slack):
    settings = SolverSettings(inner=10, hybrid_dat_coordinates="auto", audit_contact_queues=True)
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
    sim = Simulation(model, cfg=SimulationCfg(dt=1 / 120, sweeps=5),
                     cache_capacity=65536, cache_slack=0.001)
    sim.enable_graph()
    schedule = sim.world.contact_schedule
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
            world.set_kinematics(moved if i == j else q, closing if i == j else np.zeros_like(q))
        sim.step()
        reports = sim.execution_report()
        for j, report in enumerate(reports):
            assert report["route"] == "guarded-grid"
            assert report["anchor"]["misses"] == int(j <= i)
            _assert_candidates(report)
        if not i:
            assert all(a[0] > b[0] for a, b in zip(reports[0]["anchor_keys"], reports[1]["anchor_keys"]))


@pytest.mark.parametrize(
    "cell,warps", [(1.0, None), (1e-4, None), *((0.014, w) for w in (1, 2, 4, 8))]
)
def test_grid_bin_coverage(monkeypatch, cell, warps):
    # Cover overflow, wide queries and striped probes of partially filled bins.
    _override_grid_cell(monkeypatch, cell, query_warps=warps)
    model, q, split = _grid_layers()
    solver = SolverSettings(inner=10, hybrid_dat_coordinates="auto", audit_contact_queues=True)
    sim = Simulation(
        model, cfg=SimulationCfg(dt=1 / 120, sweeps=5, solver=solver), cache_capacity=65536, cache_slack=0.001
    )
    sim.enable_graph()
    q[:, 0] += 0.2
    q[split:, 2] = 0.2016
    sim.world.set_kinematics(q, np.zeros_like(q))
    sim.step()
    (report,) = sim.execution_report()
    assert report["route"] == "guarded-grid"
    assert report["anchor"]["misses"] == 1
    _assert_candidates(report)
    assert all(row[0] for row in report["anchor_keys"])


@pytest.mark.parametrize("cell", [None, 1e-4, 1.0])
def test_live_grid_dirty_edge_ownership(monkeypatch, cell):
    # Distant copies exceed the shared table budget. Exercise bins, wide and spill.
    if cell is not None:
        _override_grid_cell(monkeypatch, cell)
    model, q, split = _grid_layers()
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
            assert report["route"] == "live-grid"
            _assert_candidates(report, require_pairs=True)


@pytest.mark.parametrize("joint,mode", [
    (False, "fixed"), (False, "adaptive"), (False, "refinement"),
    (True, "fixed"), (True, "adaptive"),
])
def test_mesh_assembly_overlap_matches_serial(monkeypatch, joint, mode):
    from enjade.common import runtime as gpu

    options = dict(inner_rtol=1e-4, outer_speed=.01) if mode == "adaptive" else {}

    def run():
        sim = make(joint=joint, refinement=mode == "refinement", **options)
        assert all(s.overlap_bulk for s in sim._solvers)
        trajectory = replay(sim, True)
        return trajectory, sim.execution_report()

    def serial(left, right):
        left()
        right()

    trajectory, counters = run()
    monkeypatch.setattr(gpu, "independent", serial)
    expected, reference = run()
    np.testing.assert_array_equal(trajectory, expected)
    assert counters == reference


def test_resident_joint_sweeps_match_split(monkeypatch):
    from enjade.model.joint_dat import JointBlockStep

    bindings = []
    original = JointBlockStep.bind_resident

    def bind(self, jobs):
        bindings.append(jobs)
        original(self, jobs)

    monkeypatch.setattr(JointBlockStep, "bind_resident", bind)
    resident = replay(make(joint=True), False)
    assert bindings
    monkeypatch.setattr(
        JointBlockStep, "bind_resident", lambda self, jobs: self.initialize_propagation(self.rounds)
    )
    np.testing.assert_array_equal(resident, replay(make(joint=True), False))


def test_mesh_budget_tracks_device_and_query_pressure():
    from types import SimpleNamespace

    from enjade.solver._schedule.policy import MeshBudget

    # Fixed topology, simulated device capacities. Query parallelism scales
    # through the four compiled specializations, even without a shared table.
    budget = MeshBudget(128, 1536, 1)
    assert [budget.frontier(20000, q, None)[1] for q in (768, 1536, 3072, 6144)] == [8, 4, 2, 1]
    world = SimpleNamespace(n=191 * 128, tree_specs=[], model=SimpleNamespace(mpm=None))
    assert budget.page_grids(world) is None
    many = MeshBudget(128, 1536, 8)
    assert many.share == budget.share // 8
    assert many.page_grids(world) == (96, 191)
    world.n = 256 * 128
    assert many.page_grids(world) == (128, many.share)
    world.n = 512 * 128
    assert many.page_grids(world) is None
    assert many.frontier(20000, 768, None)[1] == 1
    assert many.supports_grid(512, 512)
    assert not many.supports_grid(511, 512)
    assert not many.supports_grid(513, 512)


def test_response_grid_tracks_topology_and_device_share():
    from types import SimpleNamespace

    from enjade.solver._schedule.policy import MeshBudget

    small = SimpleNamespace(n=17, tree_specs=[], model=SimpleNamespace(mpm=None))
    large = SimpleNamespace(n=300000, tree_specs=[], model=SimpleNamespace(mpm=None))
    for sms in (24, 128, 188):
        for concurrent in (1, 2, 8, 64, 4096):
            budget = MeshBudget(sms, 1536, concurrent)
            assert budget.response_grid(budget.contact_grid(small)) == 1
            grid = budget.contact_grid(large)
            assert budget.response_grid(grid) == min(2 * sms, budget.share)
    budget = MeshBudget(188, 1536, 1)
    assert budget.response_grid(256) == 256


def test_guard_rechecks_wrapped_tiles_and_recovers():
    model, q, split = _grid_layers()
    sim = Simulation(
        model,
        cfg=SimulationCfg(
            dt=1 / 120,
            sweeps=5,
            gravity=(0, 0, 0),
            solver=SolverSettings(inner=10, hybrid_dat_coordinates="auto", audit_contact_queues=True),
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
    assert report["anchor"]["checks"] == 5
    assert report["anchor"]["misses"] == 4
    assert report["anchor"]["first_tile_rejects"] == 2
    _assert_candidates(report)


def test_concurrent_cached_page_grids_swap():
    from enjade.model.mesh import grid
    from enjade.model.scene import Model

    # Identical topology and one capture. The two worlds exchange a stack
    # and separated sheets without changing the timestep or solver.
    points, faces = grid((-0.04, -0.04, 0.2), 9, 0.08, alternating=False)
    layer = points.numpy()
    sheets = 5
    triangles = np.vstack([faces.numpy() + i * len(layer) for i in range(sheets)])

    def stacked(gap):
        return np.vstack([layer + np.array([0, 0, gap * i], np.float32) for i in range(sheets)])

    poses = [stacked(0.02), stacked(0.0016)]
    model = Model.mesh(poses[0], triangles, collision_thickness=0.0005)
    model.contact.capacity = 65536
    solver = SolverSettings(inner=10, hybrid_dat_coordinates="auto", audit_contact_queues=True)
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
            stats = report["page_grids"]
            assert stats["blocks"][0] < stats["blocks"][1] == report["grid"]
            assert report["cache"][0] > 0
            assert (stats["dense_reuse"] > previous[i]) == bool(order[i]), report
            previous[i] = stats["dense_reuse"]
            _assert_candidates(report)


@pytest.mark.parametrize("kind", [0, 1], ids=["vertex_triangle", "edge_edge"])
def test_capture_filters_only_rigid_self_and_excluded_pairs(kind):
    from enjade.common.fields import Field
    from enjade.solver._schedule.search import _filter_rigid_pairs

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
    items = np.array([[0, 1, 0], [2, 3, 1], [4, 5, 6], [8, 9, 10], [12, 13, 14]], np.int32)
    pairs = np.array([[0, 0, i, i] for i in range(1, 5)], np.int32)
    np.testing.assert_array_equal(_filter_rigid_pairs(pairs, items, kind, layout), pairs[2:])
    layout[Field.body_collision_filter] = 0
    np.testing.assert_array_equal(_filter_rigid_pairs(pairs, items, kind, layout), pairs[1:])


def test_box_rows_keep_body_sign_vertex_axis_order():
    from enjade.solver._hybrid_dat.spatial import _box_rows

    counts = (3, 8, 5)
    owners = np.r_[np.full(7, -1), np.repeat(np.arange(len(counts)), counts)]
    expected = [
        (v, sign * axis)
        for body in range(len(counts))
        for sign in (1, -1)
        for v in np.flatnonzero(owners == body)
        for axis in (1, 2, 3)
    ]
    np.testing.assert_array_equal(_box_rows(7, counts), expected)


def test_spatial_surface_lifetime(monkeypatch):
    from enjade.contact import dat_joint

    sources = []
    bind = dat_joint.bind_program

    def record(kernel, *args, **kwargs):
        if kernel is dat_joint.prepare_point_modes:
            sources.append(args[0])
        return bind(kernel, *args, **kwargs)

    monkeypatch.setattr(dat_joint, "bind_program", record)
    sim = make(n=3, joint=True)
    first, second, third = sources
    assert first.box is second.box is third.box
    assert first.points is second.points is third.points
    for field in ("anchor", "trial", "modes", "caps", "joint_values", "mesh_ids"):
        assert len({getattr(source, field).data_ptr() for source in sources}) == 3
    assert len({s.contact_history.state.data_ptr() for s in sim.runtime_batches}) == 3
    assert not sim.preparation.spatial_surfaces

    other = _articulated(cloth(9, size=0.4, height=0.1), scale=1.1)
    other.contact.capacity = 4096
    sim.replace_world(2, other, None, None)
    for reset in (False, True):
        if reset:
            sim.reset()
        a, b, c = sources[-3:]
        assert a.points is b.points and a.points is not c.points
        np.testing.assert_array_equal(
            c.points.numpy().reshape(-1, 3), np.concatenate([body.points for body in other.bodies])
        )
        assert not sim.preparation.spatial_surfaces
        assert sim.capture_run().launch(2).result()["error"] == 0


def test_cloth_fb_reuses_exports_but_rebinds_world_buffers(tmp_path, monkeypatch):
    from shutil import copytree

    from enjade.aot.dispatch import artifact_directory, runtime_library
    from enjade.solver._hybrid_dat import force_gap

    root = tmp_path / "hybrid_dat"
    copytree(artifact_directory("hybrid_dat"), root)
    (tmp_path / "pcg_artifacts").symlink_to(artifact_directory("pcg_artifacts").resolve())
    monkeypatch.setenv("VERTEX_KERNEL_LIBRARY", str(runtime_library().directory))
    monkeypatch.setenv("VERTEX_NATIVE_DIR", str(tmp_path))
    sim = make(joint=True, slack=0.001, cloth_only_fb_offset=True)
    first, second = (solver.contact for solver in sim._solvers)
    assert first.fb_kernels is second.fb_kernels
    assert first.force_settings.data_ptr() != second.force_settings.data_ptr()
    assert not sim.capture_run().launch(2).result()["error"]
    sim.reset()
    for solver in sim._solvers:
        assert solver.contact.fb_kernels is first.fb_kernels
        assert solver.contact.force_settings.data_ptr() != first.force_settings.data_ptr()
    assert not sim.capture_run().launch(2).result()["error"]

    # A warm cache must not hide a corrupted artifact.
    (root / "invalid").write_bytes(b"invalid")
    (root / "invalid").replace(root / "recovery.so")
    with pytest.raises(RuntimeError, match="does not match inventory"):
        force_gap.cloth_fb_kernels()


def test_device_windows_only_read_back_at_host_boundaries(monkeypatch):
    from enjade.common import runtime as gpu

    sim = make(n=3, joint=True, slack=0.001, audit_contact_queues=True, outer_speed=0.01, inner_rtol=1e-4)
    run = sim.capture_run(record=4)
    producer = gpu.Stream()
    rt = gpu.cudart
    submit = gpu._cuda
    calls = []

    def trace(fn, *args):
        if fn in (rt.cudaMemcpy, rt.cudaMemcpyAsync, rt.cudaStreamSynchronize, rt.cudaDeviceSynchronize):
            calls.append(fn)
        return submit(fn, *args)

    monkeypatch.setattr(gpu, "_cuda", trace)
    with gpu.stream(producer):
        run.launch([1, 0, 2])
        run.launch(2)
    assert calls == []

    result = run.result()
    assert calls == [rt.cudaMemcpyAsync, rt.cudaStreamSynchronize]
    assert result["error"] == 0
    assert [world["completed"] for world in result["worlds"]] == [3, 2, 4]
    calls.clear()
    reports = sim.execution_report()
    assert calls == [rt.cudaMemcpyAsync, rt.cudaStreamSynchronize]
    assert [report["outer"]["calls"] for report in reports] == [3, 2, 4]
    for report in reports:
        _assert_candidates(report)


def test_step_reads_all_status_rows_and_rejects_failure(monkeypatch):
    from enjade.common import runtime as gpu

    sim = make(n=3)
    sim.enable_graph()
    sim.step()
    # Simulate a failure in just the middle world after the step cleared stale errors.
    sim.worlds[0].count[2:3].fill_(2)
    monkeypatch.setattr(
        sim.graph, "replay", lambda: sim.runtime_batches[1].integration.status[:, 2:].fill_(1)
    )
    reads = []
    export = gpu.Tensor.numpy

    def record(tensor):
        reads.append(tensor.shape)
        return export(tensor)

    monkeypatch.setattr(gpu.Tensor, "numpy", record)
    with pytest.raises(RuntimeError, match="Contact/candidate"):
        sim.step()
    assert reads == [(3, 3)]
    assert sim.failed and sim.time == sim.dt


@pytest.mark.parametrize("kind", ["dynamic", "no_self_contact"])
@pytest.mark.parametrize("index", [0, 1])
def test_mixed_auto_matches_single_world(kind, index):
    from solver_helpers import box

    sheet = cloth(5)
    other = sheet.with_bodies([box()]) if kind == "dynamic" else sheet.clone()
    if kind == "no_self_contact":
        other.contact.self_contact = False
    sheet.contact.capacity = other.contact.capacity = 512

    def replay_positions(sim):
        run = sim.capture_run(record=3)
        assert not run.launch(3).result()["error"]
        return [r.positions.numpy() for r in run.records]

    sim = Simulation(sheet, num_envs=2, cache_capacity=1024)
    sim.replace_world(index, other, None, None)
    options = sim.effective_pcg_options
    assert options[index].hybrid_dat_coordinates is None
    assert options[1 - index].hybrid_dat_coordinates == "unit"
    assert sim.dat_report(1 - index)
    with pytest.raises(ValueError, match="hybrid DAT"):
        sim.dat_report(index)
    actual = replay_positions(sim)
    for i, model in ((index, other), (1 - index, sheet)):
        expected, = replay_positions(Simulation(model, cache_capacity=1024))
        np.testing.assert_array_equal(actual[i], expected)


def test_failed_world_rebuild_preserves_replay(monkeypatch):
    from enjade.solver._schedule.execution import Execution

    sim = make()
    run = sim.capture_run(record=4)
    assert not run.launch(2).result()["error"]
    worlds, solvers, batches = tuple(sim.worlds), tuple(sim._solvers), tuple(sim.runtime_batches)
    stats = sim.preparation.statistics.copy()
    bind = Execution.bind

    def fail_after_binding(self, owner, world):
        bind(self, owner, world)
        if world not in worlds:
            raise RuntimeError("injected late failure")

    with monkeypatch.context() as patch:
        patch.setattr(Execution, "bind", fail_after_binding)
        with pytest.raises(RuntimeError, match="injected late failure"):
            sim.replace_world(0, cloth(6), None, None)
    assert tuple(sim.worlds) == worlds
    assert tuple(sim._solvers) == solvers
    assert tuple(sim.runtime_batches) == batches
    assert sim.preparation.statistics == stats
    assert not run.launch(2).result()["error"]
    reference = make().capture_run(record=4)
    assert not reference.launch(4).result()["error"]
    for actual, expected in zip(run.records, reference.records, strict=True):
        np.testing.assert_array_equal(actual.positions.numpy(), expected.positions.numpy())
    # The run already advanced time. Continue through the step API after replacement.
    sim.replace_world(0, cloth(6), None, None)
    assert sim.worlds[0].n == 36 and sim.worlds[1] is worlds[1]
    sim.enable_graph()
    sim.step()


@pytest.mark.parametrize("sweeps", [3, 4, 5])
def test_first_response_runs_once_in_fixed_graph(sweeps):
    from enjade.common import runtime as gpu

    sim = make(n=1)
    sim.sweeps = sweeps
    contact = sim._solvers[0].contact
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


def test_mixed_auto_keeps_world_indices_on_recapture():
    other = cloth(5)
    other.contact.self_contact = False
    sim = make()
    sim.replace_world(0, other, None, None)
    run = sim.capture_run(record=3)
    assert not run.launch(1).result()["error"]
    run.set_global_ccd(True)
    assert all("CCD" in sim.dat_report(i)["dat_solver"] for i in range(2))
    assert not run.launch(1).result()["error"]
    run.set_global_ccd(False)
    run.set_iteration_budget(outer=4, inner=7)
    with pytest.raises(ValueError, match="hybrid DAT"):
        sim.dat_report(0)
    assert sim.dat_report(1)["cloth_final_lp"] == "scalar"
    options = sim.effective_pcg_options
    assert [(o.hybrid_dat_coordinates, o.inner) for o in options] == [(None, 7), ("unit", 7)]
    assert not run.launch(1).result()["error"]


def test_failed_mpm_replacement_preserves_embedding(monkeypatch):
    from enjade import Model
    from enjade.model.particles import MPMAlgo, MPMClay, MPMSettings
    from enjade.solver._schedule.execution import Execution

    settings = MPMSettings(nodes=8, spacing=0.1, gravity=(0, 0, 0), sweeps=2, boundary=1)
    particles = MPMAlgo([[0.35, 0.35, 0.35]], [0.001], material=MPMClay(density=1000), settings=settings)
    model = Model.mesh([], mpm=particles)
    cfg = SimulationCfg(dt=settings.dt, gravity=settings.gravity, sweeps=settings.sweeps,
                        solver=SolverSettings(residual_forwarding=False))
    sim = Simulation(model, cfg=cfg)
    original = particles.embedding_state.positions

    def fail(*args):
        raise RuntimeError("injected MPM failure")

    with monkeypatch.context() as patch:
        patch.setattr(Execution, "bind", fail)
        with pytest.raises(RuntimeError, match="injected MPM failure"):
            sim.replace_world(0, model, None, None)
    assert particles.embedding_state.positions is original
    sim.step()


@pytest.mark.parametrize("affine", [False, True])
def test_replacement_preserves_other_rigid_world(affine):
    from solver_helpers import box

    def setup():
        sheet = cloth(5)
        model = _articulated(sheet) if affine else sheet.with_bodies([box(angular=(0.1, 0.2, 0))])
        model.contact.capacity = 1024
        options = SolverSettings.mesh_hybrid() if affine else SolverSettings()
        return Simulation(model, num_envs=2, cfg=SimulationCfg(sweeps=4, solver=options))

    sim = setup()
    peer = sim.worlds[1]
    retained = sim._solvers[1]
    for _ in range(2):
        sim.step()
    fields = ["body_pose", "body_velocity", "body_force", "body_target"]
    if affine:
        fields += ["joint_control", "joint_state", "joint_multiplier", "joint_error"]
    else:
        fields += ["body_rotation_rate"]
    saved = {name: getattr(peer, name).numpy().copy() for name in fields}
    sim.replace_world(0, sim.worlds[0].model, None, None)
    assert sim.worlds[1] is peer
    assert sim._solvers[1] is retained
    for name in fields:
        np.testing.assert_array_equal(getattr(peer, name).numpy(), saved[name], err_msg=name)
    sim.step()
    reference = setup()
    for _ in range(3):
        reference.step()
    np.testing.assert_array_equal(peer.body_pose.numpy(), reference.worlds[1].body_pose.numpy())
    np.testing.assert_array_equal(peer.positions(), reference.worlds[1].positions())


def test_replacement_releases_unused_material_plans():
    sim = make()
    kept = sim.runtime_batches[0].local_data.plan
    rest = sim.worlds[0].rest
    assert sim.worlds[1].rest.data_ptr() == rest.data_ptr()
    assert sim.worlds[0].contact_history.keys.data_ptr() != sim.worlds[1].contact_history.keys.data_ptr()
    original = rest.numpy().copy()
    for n in (4, 5, 6):
        sim.replace_world(1, cloth(n), None, None)
        assert sim.worlds[0].rest is rest
        assert sim.worlds[1].rest.shape == (n * n, 3)
        assert sim.worlds[1].rest.data_ptr() != rest.data_ptr()
        np.testing.assert_array_equal(rest.numpy(), original)
        assert sim.runtime_batches[0].local_data.plan is kept
        assert len(sim.preparation.compact_plans) == 2


def test_replace_preserves_live_adaptive_counters():
    sim = make(inner_rtol=1e-4, outer_speed=0.01, audit_contact_queues=True)
    sim.enable_graph()
    sim.step()
    sim.step()
    before = sim.execution_report()
    peer = sim._solvers[0]
    sim.replace_world(1, cloth(5), None, None)
    after = sim.execution_report()
    assert sim._solvers[0] is peer
    assert after[0] == before[0]
    assert after[1]["outer"]["calls"] == 0
    sim.step()
    first, second = sim.execution_report()
    assert first["outer"]["calls"] == 3 and second["outer"]["calls"] == 1
    _assert_candidates(first)
    _assert_candidates(second)


def test_replace_preserves_ccd_switch_and_restore():
    sim = make()
    run = sim.capture_run()
    run.set_global_ccd(True)
    sim.replace_world(1, cloth(5), None, None)
    with pytest.raises(RuntimeError, match="invalidated"):
        run.launch(1)
    assert all("CCD" in sim.dat_report(i)["dat_solver"] for i in range(2))
    next_run = sim.capture_run()
    next_run.set_global_ccd(False)
    assert all(sim.dat_report(i)["cloth_final_lp"] == "scalar" for i in range(2))
    assert not next_run.launch(2).result()["error"]


def test_failed_ccd_rebind_keeps_each_world_report_and_capture():
    from solver_helpers import box

    sim = make()
    sim.replace_world(1, cloth(5).with_bodies([box()]), None, None)
    run = sim.capture_run()
    previous = [(s.accept, s.final_accept) for s in sim._solvers]
    with pytest.raises(ValueError, match="maximal-coordinate"):
        run.set_global_ccd(True)
    assert not sim._using_ccd
    assert [(s.accept, s.final_accept) for s in sim._solvers] == previous
    assert sim.dat_report(0)["cloth_final_lp"] == "scalar"
    with pytest.raises(ValueError, match="hybrid DAT"):
        sim.dat_report(1)
    assert not run.launch(2).result()["error"]


def test_replacement_retains_unmodified_material_templates():
    sim = make(pd_cloth=True)
    sim.replace_world(1, cloth(6), None, None)
    for batch in sim.runtime_batches:
        assert np.any(batch.local_data.plan.elements.numpy()[:, 6] & 4)
    sim.solver_options.pd_cloth = False
    assert sim.preparation.statistics["compact-plan"] == 2
    for batch in sim.runtime_batches:
        assert not np.any(batch.local_data.plan.elements.numpy()[:, 6] & 4)


def test_material_changes_require_rebuild_on_every_execution_path():
    sim = make()
    peer = sim.worlds[1]
    peer.update_material(tri_materials=peer.model.data.tri_materials, stiffness_scale=8)
    sim.replace_world(0, cloth(6), None, None)
    for attempt in (sim.step, sim.capture_run, sim.enable_graph):
        with pytest.raises(RuntimeError, match="material"):
            attempt()
    assert sim.device_run is sim.graph is None
    sim.reset()
    assert not sim.capture_run().launch(1).result()["error"]


def test_replacement_keeps_coarse_switch_consistent(monkeypatch):
    sim = make(coarse_modes=5)
    run = sim.capture_run()
    sim.set_coarse_correction(False)
    with monkeypatch.context() as patch:
        def fail():
            raise RuntimeError("injected capture failure")

        patch.setattr(run, "_capture_frames", fail)
        with pytest.raises(RuntimeError, match="injected"):
            sim.set_coarse_correction(True)
    assert all(s.pcg.solve == s.pcg._solve for s in sim._solvers)
    assert not run.launch(1).result()["error"]
    sim.replace_world(1, cloth(6), None, None)
    assert all(s.pcg.solve == s.pcg._solve for s in sim._solvers)
    sim.set_coarse_correction(True)
    assert all(s.pcg.solve == s.pcg.coarse.solve for s in sim._solvers)
    sim.step()


def test_failed_reset_preserves_active_run(monkeypatch):
    from enjade.solver._schedule.execution import Execution

    sim = make()
    run = sim.capture_run(record=3)
    run.launch(2)
    old = tuple(sim.worlds)

    def fail(*args):
        raise RuntimeError("injected reset failure")

    with monkeypatch.context() as patch:
        patch.setattr(Execution, "bind", fail)
        with pytest.raises(RuntimeError, match="injected reset failure"):
            sim.reset()
    assert sim.device_run is run
    assert tuple(sim.worlds) == old
    assert run.launch(1).result()["completed"] == 3
    reference = make().capture_run(record=3)
    assert not reference.launch(3).result()["error"]
    for actual, expected in zip(run.records, reference.records, strict=True):
        np.testing.assert_array_equal(actual.positions.numpy(), expected.positions.numpy())


def test_live_graph_configuration_and_stream_handoff():
    from enjade.common import runtime as gpu

    sim = make(coarse_modes=5)
    sim.set_coarse_correction(False)
    sim.solver_options.inner = 9
    assert all(s.pcg.solve == s.pcg._solve for s in sim._solvers)
    sim.enable_graph()
    run = sim.capture_run()
    assert sim.graph is None
    for toggle in (sim.set_coarse_correction, run.set_global_ccd):
        with pytest.raises(ValueError, match="boolean"):
            toggle("False")
    producer = gpu.Stream()
    with gpu.stream(producer):
        sim.set_coarse_correction(True)
        run.set_iteration_budget(outer=4, inner=6)
        run.set_global_ccd(True)
    assert run.previous_stream is producer
    assert all(opt.inner == 6 for opt in sim._execution.settings.values())
    assert not run.launch(2).result()["error"]


def test_rebind_failure_keeps_original_budget_and_stream(monkeypatch):
    from enjade.common import runtime as gpu

    sim = make()
    run = sim.capture_run()
    previous = run.previous_stream

    def fail():
        raise RuntimeError("injected budget failure")

    with monkeypatch.context() as patch, gpu.stream(gpu.Stream()):
        patch.setattr(run, "_capture_frames", fail)
        with pytest.raises(RuntimeError, match="injected"):
            run.set_iteration_budget(outer=4, inner=6)
    assert run.previous_stream is previous
    assert (sim.sweeps, sim.solver_options.inner) == (5, 10)
    assert all(s.pcg.inner == 10 for s in sim._solvers)
    assert not run.launch(1).result()["error"]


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
    done.copy_([True, False])
    for _ in range(2):
        status = run.reset(mask=done).result()
        assert [w["completed"] for w in status["worlds"]] == [0, 1]
        assert not sheet.contact_history.control.numpy().any()
        assert sheet.contact_history.free_count.item() == sheet.cap
        assert not len(sheet.contact_snapshot()["ids"])
        np.testing.assert_array_equal(sheet.positions(), q)
        sheet.set_kinematics(moved, closing)
        assert not run.launch([1, 0]).result()["error"]
        assert len(sheet.contact_snapshot()["ids"]) == count
        np.testing.assert_allclose(sheet.positions(), expected, atol=1e-6, rtol=0)
        np.testing.assert_array_equal(peer.positions(), other_positions)
        for name, values in peer.contact_snapshot().items():
            np.testing.assert_array_equal(values, other_contacts[name])
        for report in sim.execution_report():
            _assert_candidates(report)
