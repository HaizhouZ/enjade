import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest

from enjade.common import runtime as gpu
from enjade.common.fields import Field
from enjade.contact.data import ContactHistoryData, SearchData
from enjade.contact.runtime_dat import (
    SearchCoverageAlgo,
    SearchPagesAlgo,
    SearchTreeAlgo,
)
from enjade.model.body_model import BodyModel
from enjade.model.robot import load_urdf
from enjade.model.scene import Model
from enjade.solver.data import IntegrationData
from enjade.solver.runtime import Simulation, SimulationCfg


def test_cache_dependency_mask():
    rng = np.random.default_rng(218)
    for vertices in (1, 31, 127, 128, 129, 1979, 8193):
        worlds = 3
        guard = np.zeros((worlds, 1, 2), np.int32)
        guard[:, 0, 0] = 1
        data = SearchData()
        data.saved_settings = gpu.zeros((worlds, 14))
        data.control = gpu.zeros((worlds, 6), dtype="int32")
        data.guard_partial = gpu.tensor(guard)
        data.Counts = gpu.zeros((worlds, 19), dtype="int32")
        data.vertex_dirty = gpu.zeros((worlds, vertices), dtype="int32")
        data.DependencyMask = gpu.zeros((worlds, 32), dtype="int32")
        history = ContactHistoryData.__new__(ContactHistoryData)
        history.control = gpu.zeros((worlds, 4), dtype="int32")
        integration = IntegrationData()
        integration.integers = gpu.zeros((worlds, 256), dtype="int32")
        integration.status = gpu.zeros((worlds, 3), dtype="int32")
        integration.settings = gpu.zeros((worlds, 14))
        owner = SearchCoverageAlgo(data, integration=integration, history=history)
        publish = owner._bind_search("coverage_publish", 0, owner.prepared)
        graph = gpu.Graph()
        with graph.capture():
            publish()
        for epoch in range(4):
            if epoch == 2:
                previous = data.DependencyMask
                previous_bits = previous.numpy()
                data.DependencyMask = gpu.zeros_like(previous)
                graph = gpu.Graph()
                with graph.capture():
                    publish()
            dirty = rng.integers(0, 2, (worlds, vertices), dtype=np.int32)
            dirty[0] = epoch % 2
            data.vertex_dirty.copy_(dirty)
            graph.replay()
            if epoch == 2:
                np.testing.assert_array_equal(previous.numpy(), previous_bits)
            actual = data.DependencyMask.numpy().view(np.uint32)
            expected = np.zeros((worlds, 32), np.uint32)
            for w in range(worlds):
                for v in np.flatnonzero(dirty[w]):
                    bucket = int(v) * 1024 // vertices
                    expected[w, bucket // 32] |= np.uint32(1 << (bucket % 32))
            np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("recycled", [None, 0, 2])
def test_cache_publication(recycled):
    worlds, vertices, groups, pages, capacity = 3, 4097, 4, 8, 32
    triangles = np.array([[0, 1, 4096], [1024, 1025, 1026]], np.int32)
    edges = np.array([[0, 0, 64, 65], [0, 0, 2048, 2049]], np.int32)
    integers = np.zeros((worlds, 256), np.int32)
    integers[:, Field.surface_tri_indices] = 128
    integers[:, Field.surface_edge_indices] = 144
    integers[:, 128:134] = triangles.ravel()
    integers[:, 144:152] = edges.ravel()
    counts = np.array([[3, 0, 20, 1], [0, 2, 1, 17], [1, 1, 0, 0]], np.int32)
    raw = np.zeros((worlds, capacity, 4), np.int32)
    queue = np.zeros((worlds, capacity, 2), np.int32)
    expected = np.zeros((worlds, groups, 32), np.uint32)
    rng = np.random.default_rng(108)
    for w in range(worlds):
        rows = []
        for primary, count in enumerate(counts[w]):
            for ordinal in range(count):
                secondary = (ordinal * 31 + w) % vertices if primary < 2 else ordinal % 2
                rows.append((primary, ordinal, secondary))
                ids = (
                    [*triangles[primary], secondary]
                    if primary < 2
                    else [*edges[primary - 2, 2:], *edges[secondary, 2:]]
                )
                for v in ids:
                    bucket = int(v) * 1024 // vertices
                    expected[w, primary, bucket // 32] |= np.uint32(1 << (bucket % 32))
        rng.shuffle(rows)
        for row, (primary, ordinal, secondary) in enumerate(rows):
            queue[w, row] = primary, ordinal
            raw[w, row] = primary, ordinal, row, secondary
    control = np.zeros((worlds, 6 if recycled is None else 8), np.int32)
    free = np.tile(np.arange(pages, dtype=np.int32), (worlds, 1))
    if recycled is not None:
        control[:, 7] = recycled
        free.fill(-1)
        if recycled:
            free[:, -recycled:] = np.arange(recycled, dtype=np.int32)
    control[:, 0] = 1
    control[:, 1] = counts.sum(1)
    changed = np.ones((worlds, groups), np.int32)
    changed[2, 3] = 0
    expected[2, 3] = np.uint32(0xFFFFFFFF)
    values = dict(
        I=gpu.tensor(integers),
        Dirty=gpu.zeros((worlds, vertices), dtype="int32"),
        Control=gpu.tensor(control),
        Counts=gpu.tensor(counts),
        Heads=gpu.full((worlds, groups), -1, dtype="int32"),
        Lengths=gpu.zeros((worlds, groups), dtype="int32"),
        Changed=gpu.tensor(changed),
        Mask=gpu.full((worlds, groups, 32), -1, dtype="int32"),
        Pages=gpu.zeros((worlds, pages, 3), dtype="int32"),
        Free=gpu.tensor(free),
        State=gpu.tensor(np.tile(np.array([pages, recycled or 0, 0], np.int32), (worlds, 1))),
        Failure=gpu.zeros((worlds, 3), dtype="int32"),
        Raw=gpu.tensor(raw),
        Queue=gpu.tensor(queue),
        Canonical=gpu.zeros((worlds, pages * 16, 4), dtype="int32"),
        Sizes=gpu.zeros((worlds, 2), dtype="int32"),
        triangles=2,
        capacity=capacity,
        jobs=2,
    )
    owner = SearchPagesAlgo.__new__(SearchPagesAlgo)
    owner.pages = SearchData()
    owner.integration = IntegrationData()
    owner.integration.integers, owner.integration.status = values["I"], values["Failure"]
    owner.integration.positions = gpu.zeros((worlds, vertices, 3))
    owner.jobs = values["jobs"]
    owner.pages.control, owner.pages.vertex_dirty = values["Control"], values["Dirty"]
    owner.pages.triangles, owner.pages.capacity = values["triangles"], values["capacity"]
    owner.pages.Raw, owner.pages.Queue = values["Raw"], values["Queue"]
    owner.pages.Counts, owner.pages.Sizes = values["Counts"], values["Sizes"]
    owner.pages.Canonical, owner.pages.Heads = values["Canonical"], values["Heads"]
    owner.pages.Lengths, owner.pages.Mask = values["Lengths"], values["Mask"]
    owner.pages.Changed, owner.pages.Pages = values["Changed"], values["Pages"]
    owner.pages.Free, owner.pages.State = values["Free"], values["State"]
    owner.pages.DependencyMask = gpu.zeros((worlds, 32), dtype="int32")
    owner.pages.node_dirty = gpu.zeros((worlds, vertices), dtype="int32")
    calls = (
        owner._bind_search("group_prefix_tiles", 256),
        owner._bind_search("group_prefix_offsets", 256, owner.pages.capacity, owner.pages.triangles),
        owner._bind_search("group_scatter", 128, owner.jobs, owner.pages.triangles),
    )
    graph = gpu.Graph()
    with graph.capture():
        for call in calls:
            call()
    graph.replay()
    np.testing.assert_array_equal(values["Failure"].numpy(), 0)
    np.testing.assert_array_equal(values["Mask"].numpy().view(np.uint32), expected)
    heads, page_data = values["Heads"].numpy(), values["Pages"].numpy()
    canonical = values["Canonical"].numpy()
    for w in range(worlds):
        for row in range(control[w, 1]):
            primary, ordinal = queue[w, row]
            page = heads[w, primary]
            for _ in range(ordinal // 16):
                page = page_data[w, page, 0]
            np.testing.assert_array_equal(canonical[w, page * 16 + ordinal % 16], raw[w, row])


def test_collision_options():
    dt, frames = 1 / 120, 10
    body = BodyModel([], [], 1, np.eye(3), translation=[0, 0, 1])
    model = Model.mesh([], bodies=[body])
    simulation = Simulation(model, num_envs=2, cfg=SimulationCfg(dt=dt, sweeps=5))
    run = simulation.capture_run()
    run.launch(frames)
    assert run.result()["error"] == 0
    expected_z = 1 - 9.81 * dt**2 * frames * (frames + 1) / 2
    for world in simulation.worlds:
        np.testing.assert_allclose(world.body_pose.numpy()[0, 2], expected_z, atol=3e-6)
        np.testing.assert_allclose(world.body_velocity.numpy()[0, 2], -9.81 * dt * frames, atol=5e-5)
        assert world.n == 0
    vertices = np.array([[0, 0, 0], [0.01, 0, 0], [0, 0.01, 0], [0, 0, 0.01]])
    surface = BodyModel(
        vertices,
        [[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]],
        1,
        np.eye(3),
        translation=[1, 0, 1],
    )
    for bodies in ([body, surface], [surface, body]):
        mixed = Model.mesh([], bodies=bodies)
        mixed.contact.self_contact = False
        sim = Simulation(mixed, cfg=SimulationCfg(dt=dt, sweeps=5))
        execution = sim.capture_run()
        execution.launch(frames)
        assert execution.result()["error"] == 0
        np.testing.assert_allclose(sim.worlds[0].body_pose.numpy()[:, 2], expected_z, atol=3e-6)
    with tempfile.TemporaryDirectory() as directory:
        directory = Path(directory)
        root = ET.parse("experiments/robot/fixtures/arm.urdf").getroot()
        for link in root.findall("link"):
            for collision in link.findall("collision"):
                link.remove(collision)
        path = directory / "empty.urdf"
        path.write_text(ET.tostring(root, encoding="unicode"))
        robot = load_urdf(path, self_collision=False)
        assert len(robot.bodies) == 2 and all(len(b.points) == 0 for b in robot.bodies)
        model = robot.to_model()
        model.contact.rigid_dat = False
        model.save(directory / "model.npz")
        model = Model.load(directory / "model.npz")
        assert not model.contact.rigid_dat
        np.testing.assert_array_equal(model.data.excluded_body_pairs, [[0, 1]])
        simulation = Simulation(model, cfg=SimulationCfg(dt=dt, sweeps=20))
        run = simulation.capture_run()
        run.launch(frames)
        assert run.result()["error"] == 0
        world = simulation.worlds[0]
        assert world.header[Field.rigid_dat_disabled] == 1
        integers = world.integers.numpy()
        offset = integers[Field.body_collision_filter]
        np.testing.assert_array_equal(integers[offset : offset + 4], [0, 1, 1, 0])
        assert np.isfinite(world.body_pose.numpy()).all()


def test_small_tree_grow():
    rng = np.random.default_rng(83)
    n, ni, nn = 9, 512, 7
    tree = gpu.tensor(
        [
            [1, 4, 7, -1],
            [2, 3, 4, -1],
            [-1, -1, 3, 0],
            [-1, -1, 4, 1],
            [5, 6, 7, -1],
            [-1, -1, 6, 2],
            [-1, -1, 7, 3],
        ],
        dtype=gpu.int32,
        device="cuda",
    )
    for worlds in (1, 8):
        integer = gpu.zeros((worlds, ni), dtype=gpu.int32, device="cuda")
        integer[:, Field.surface_tri_indices] = 300
        integer[:, Field.surface_edge_indices] = 350
        integer[:, 300:312] = np.arange(12, dtype=np.int32)[None] % n
        edges = np.zeros((4, 4), np.int32)
        edges[:, 2:] = np.arange(8, dtype=np.int32).reshape(4, 2)
        integer[:, 350:366] = edges.ravel()[None]
        nodes = gpu.tensor(np.tile(tree.numpy(), (worlds, 1)))
        leaf = gpu.tensor(np.tile(np.array([2, 3, 5, 6], np.int32), worlds))
        parent = gpu.tensor(np.tile(np.array([-1, 0, 1, 1, 0, 4, 4], np.int32), (worlds, 1)))
        levels = np.tile([2, 1, 0, 0, 1, 0, 0], (worlds, 1))
        for kind in (0, 1):
            for curved in (False, True):
                order = gpu.tensor(np.argsort(levels, axis=1, kind="stable").astype(np.int32))
                bounds = gpu.empty((worlds * nn, 2, 3), device="cuda")
                bounds[:, 0] = float("inf")
                bounds[:, 1] = -float("inf")
                q = gpu.tensor(rng.standard_normal(size=(worlds * n, 3)).astype(np.float32))
                for step in range(8):
                    delta_host = (rng.standard_normal((worlds, n, 4 if curved else 3)) * 0.05).astype(
                        np.float32
                    )
                    if curved:
                        delta_host[:, :, 3] = np.abs(delta_host[:, :, 3])
                    delta = gpu.tensor(delta_host)
                    dirty = gpu.tensor((rng.random((worlds, n)) > 0.5).astype(np.int32))
                    if step == 0:
                        dirty.fill_(1)
                    control = gpu.ones((worlds, 6), dtype=gpu.int32, device="cuda")
                    if step == 7:
                        control[:, 0] = 0
                    flags = gpu.zeros((worlds, nn + 2), dtype=gpu.int32, device="cuda")
                    flags[:, :2] = 31
                    sizes = gpu.ones(worlds, dtype=gpu.int32, device="cuda")
                    b2, f2, s2 = bounds.clone(), flags.clone(), sizes.clone()
                    dop = gpu.zeros((worlds, 4, 6, 2))
                    dop2 = dop.clone()
                    for small, target_bounds, target_flags, target_sizes, target_dop in (
                        (False, bounds, flags, sizes, dop),
                        (True, b2, f2, s2, dop2),
                    ):
                        owner = SearchTreeAlgo.__new__(SearchTreeAlgo)
                        owner.Tree = nodes.view(worlds, nn, 4)
                        owner.Bounds = target_bounds.view(worlds, nn, 2, 3)
                        owner.Dop = target_dop
                        owner.Leaf = leaf.view(worlds, 4)
                        owner.Parents = parent
                        owner.node_offset = 2
                        owner.data = SearchData()
                        owner.data.control = control
                        owner.data.vertex_dirty = dirty
                        owner.data.node_dirty = target_flags
                        owner.data.query_sizes = target_sizes
                        owner.data.search_delta = delta
                        owner.data.slack = 0.01
                        owner.integration = IntegrationData()
                        owner.integration.integers = integer
                        owner.integration.positions = q.view(worlds, n, 3)
                        if small:
                            owner.Levels = order
                            owner.LevelRanges = gpu.tensor([[4, 0], [2, 4], [1, 6]], dtype="int32")
                            call = owner._bind_search(
                                "query_grow_small", kind, curved, False, owner.node_offset, owner.data.slack
                            )
                        else:
                            call = owner._bind_search(
                                "query_grow_warp",
                                kind,
                                128,
                                curved,
                                False,
                                owner.node_offset,
                                owner.data.slack,
                            )
                        call()
                    assert np.array_equal(bounds.numpy(), b2.numpy()), (
                        worlds,
                        kind,
                        curved,
                        step,
                        "bounds",
                    )
                    assert np.array_equal(flags.numpy(), f2.numpy()), (
                        worlds,
                        kind,
                        curved,
                        step,
                        "dirty",
                    )
                    assert np.array_equal(sizes.numpy(), s2.numpy())
                    q.copy_(q.numpy() + delta.numpy()[:, :, :3].reshape(-1, 3))


def test_hybrid_anchor_initializes_incremental_leaf_bounds():
    """Final spatial binding must not redirect the next frame's anchor refit."""
    from enjade.model.scene import cloth

    model = cloth(9, pinned=False, ground=False)
    model.contact.self_contact = True
    sim = Simulation(model, cfg=SimulationCfg(dt=1 / 60, sweeps=2), cache_capacity=8192)
    owner = sim._solvers[0]
    stages = sim.world.contact_schedule.stages
    trees = stages["anchor"].trees
    assert owner.final_accept is not None and len(trees) == 2
    for anchor, terminal in zip(trees, stages["terminal"].trees, strict=True):
        assert anchor.Dop.data_ptr() != terminal.Dop.data_ptr()
        assert not hasattr(terminal, "Parents") and not hasattr(terminal, "Levels")
    # Unchanged VT and EE leaves retain their frame-start projections on grow.
    for tree in trees:
        tree.Dop.fill_(float("nan"))
    owner.begin_frame()
    for tree in trees:
        bounds = tree.Dop.numpy()
        assert np.isfinite(bounds).all()
        assert (bounds[..., 0] <= bounds[..., 1]).all()


def test_hybrid_terminal_reuses_selected_kernel_library(tmp_path, monkeypatch):
    from enjade.aot.dispatch import artifact_directory, runtime_library
    from enjade.model.scene import cloth

    # Simulate an installation with the PCG runtime and CuTe kernels in separate roots.
    (tmp_path / "pcg_artifacts").symlink_to(
        artifact_directory("pcg_artifacts").resolve(), target_is_directory=True
    )
    monkeypatch.setenv("VERTEX_KERNEL_LIBRARY", str(runtime_library().directory))
    monkeypatch.setenv("VERTEX_NATIVE_DIR", str(tmp_path))
    model = cloth(9, pinned=False, ground=False)
    model.contact.self_contact = True
    sim = Simulation(model, num_envs=2, cfg=SimulationCfg(dt=1 / 60, sweeps=2), cache_capacity=8192)
    assert all(owner.final_accept is not None for owner in sim._solvers)
    result = sim.capture_run().launch(2).result()
    assert result["completed"] == 2 and result["error"] == 0


def test_packed_collision_vertices_are_a_permutation():
    from enjade.aot.dispatch import programs
    from enjade.common import prepare

    for n in (1, 129, 1138):
        for mask in (np.ones(n), np.zeros(n), np.arange(n) % 13 == 0):
            flags = gpu.tensor(mask.astype(np.int32))
            prefix = prepare.scan(flags)
            order = gpu.full(n, -1, dtype=gpu.int32)
            count = gpu.zeros(4, dtype=gpu.int32)
            programs().model.preparation.pack_vertices(
                flags.as_cute(0), prefix.as_cute(0), order.as_cute(0),
                count.as_cute(0), 0, gpu.current_stream().native_handle,
            )
            ids = order.numpy()
            assert count[0].item() == int(mask.sum())
            np.testing.assert_array_equal(ids[:int(mask.sum())], np.flatnonzero(mask))
            np.testing.assert_array_equal(np.sort(ids), np.arange(n))


@pytest.mark.parametrize("sweeps", [1, 2, 5])
def test_analytic_grid_contacts_and_subset_reset(sweeps):
    from enjade.model.primitive import Primitive
    from solver_helpers import box

    # Separate groups of near-touching shapes with one excluded pair.
    bodies = []
    for i in range(8):
        for j in range(2):
            b = box(center=(0.0402 * j, 0.2 * i, 0.5))
            b.primitives = (Primitive.capsule(.02, .01) if j else Primitive.sphere(.02),)
            bodies.append(b)
    model = Model.mesh([], bodies=bodies)
    model.data.excluded_body_pairs = np.array([[0, 1]], np.int32)
    cfg = SimulationCfg(dt=1/240, sweeps=sweeps)
    sim = Simulation(model, num_envs=2, cfg=cfg)
    ref = Simulation(model, cfg=cfg)
    assert ref.world.contact_grid is None
    for solver in sim.solvers:
        assert solver.dat.search_data.capacity == 128  # All 120 unordered pairs fit.
    for world in sim.worlds:
        assert world.contact_grid and world.contact_schedule is None
    run, baseline = sim.capture_run(record=6), ref.capture_run(record=6)

    def snapshot(w):
        data = w.contact_snapshot(forces_only=True)
        return {name: data[name] for name in ("keys", "ids", "normals", "lam")}

    expected = []
    for _ in range(6):
        assert baseline.launch(1).result()["error"] == 0
        expected.append(snapshot(ref.world))
    assert len(expected[0]["keys"]) == 7
    assert np.any(expected[0]["lam"])
    for step in range(6):
        if step == 3:
            run.reset([0])
        assert run.launch(1).result()["error"] == 0
        for index, w in enumerate(sim.worlds):
            frame = step % 3 if index == 0 else step
            for key, value in snapshot(w).items():
                np.testing.assert_array_equal(value, expected[frame][key])
    for i, length in enumerate((4, 7)):
        np.testing.assert_array_equal(
            run.records[i].poses[:length].numpy(), baseline.records[0].poses[:length].numpy()
        )


@pytest.mark.parametrize("rotating", [False, True])
@pytest.mark.parametrize("passes,forwarding", [(8, True), (1, False)])
def test_round_shapes_contact_transitions(rotating, passes, forwarding):
    from enjade.solver.runtime import SolverSettings
    from enjade.model.primitive import Primitive
    from solver_helpers import box

    a = box(center=(-.05, 0., .5))
    b = box(center=(.05, 0., .5))
    a.primitives = (Primitive.sphere(.02),)
    b.primitives = (Primitive.capsule(.02, .03),)
    a.velocity[0], b.velocity[0] = 1.5, -1.5
    bodies = [a, b]
    if rotating:
        b.angular_velocity[1] = 4.0
        far = box(center=(2., 0., .5))
        # Cover multiple proxy warps and a second tile of contact slots.
        far.primitives = tuple(Primitive.sphere(.02, translation=(0., .06 * i, 0.)) for i in range(128))
        bodies.insert(0, far)
    model = Model.mesh([], bodies=bodies)
    cfg = SimulationCfg(
        dt=1 / 240, sweeps=5, gravity=(0., 0., 0.),
        solver=SolverSettings(dat_max_passes=passes, residual_forwarding=forwarding),
    )
    sim = Simulation(model, num_envs=2, cfg=cfg)
    reference = Simulation(model, cfg=cfg)
    run = sim.capture_run(record=16)
    native = reference.capture_run(record=16)
    seen = []
    for _ in range(16):
        assert native.launch(1).result()["error"] == 0
        assert run.launch(1).result()["error"] == 0
        expected = reference.world.contact_snapshot(forces_only=True)
        seen.append(len(expected["keys"]))
        for world in sim.worlds:
            actual = world.contact_snapshot(forces_only=True)
            for k in ("keys", "normals", "lam"):
                np.testing.assert_array_equal(actual[k], expected[k])
    for record in run.records:
        np.testing.assert_array_equal(record.poses.numpy(), native.records[0].poses.numpy())
        np.testing.assert_array_equal(record.positions.numpy(), native.records[0].positions.numpy())
    assert seen[0] == 0 and max(seen)
    # Rotation sustains contact through frame 16. The translating pair separates.
    assert bool(seen[-1]) == rotating
    for report in sim.execution_report():
        reused, rebuilt = report["cache"]
        assert reused + rebuilt == 16 * (cfg.sweeps + 1)
        assert reused > 0


def test_cached_capsule_projection_rejects_overlapping_boxes():
    from enjade.model.primitive import Primitive
    from solver_helpers import box

    c = np.sqrt(.5)
    rotation = ((c, 0., c), (0., 1., 0.), (-c, 0., c))
    bodies = []
    for x in (0., .07):
        b = box(center=(x, 0., .5))
        b.primitives = (Primitive.capsule(.02, .09, rotation=rotation),)
        bodies.append(b)
    model = Model.mesh([], bodies=bodies)
    cfg = SimulationCfg(dt=1 / 240, sweeps=5, gravity=(0., 0., 0.))
    sim = Simulation(model, num_envs=2, cfg=cfg)
    ref = Simulation(model, cfg=cfg)
    for run in (ref, sim):
        assert run.capture_run().launch(2).result()["error"] == 0
    assert ref.solvers[0].dat.search_data.Sizes.numpy()[0, 0] > 0
    for solver in sim.solvers:
        assert solver.dat.search_data.State.numpy()[0, 2] == 0
        assert not solver.dat.search_data.Sizes.numpy().any()
    for report in sim.execution_report():
        assert report["cache"] == [11, 1]


@pytest.mark.parametrize("slack", [0., .001])
def test_partial_bvh_update_retains_other_contacts(slack):
    from enjade.model.primitive import Primitive
    from solver_helpers import box

    # The first two bodies stay in contact while the last one crosses the
    # entire initial gap in a single proposal. Only its subtree moves.
    bodies = []
    for x, y in ((0., 0.), (.0402, 0.), (0., .3), (.1, .3)):
        body = box(center=(x, y, .5))
        body.primitives = (Primitive.sphere(.02),)
        bodies.append(body)
    bodies[-1].velocity[0] = -18.
    model = Model.mesh([], bodies=bodies)
    cfg = SimulationCfg(dt=1 / 240, sweeps=5, gravity=(0., 0., 0.))
    sim = Simulation(model, num_envs=2, cfg=cfg, cache_slack=slack)
    ref = Simulation(model, cfg=cfg, cache_slack=slack)
    run, baseline = sim.capture_run(record=6), ref.capture_run(record=6)
    peak = 0
    for _ in range(6):
        assert baseline.launch(1).result()["error"] == 0
        assert run.launch(1).result()["error"] == 0
        expected = ref.world.contact_snapshot(forces_only=True)
        peak = max(peak, len(expected["keys"]))
        for world in sim.worlds:
            actual = world.contact_snapshot(forces_only=True)
            for key in ("keys", "normals", "lam"):
                np.testing.assert_array_equal(actual[key], expected[key])
    assert peak == 2
    for record in run.records:
        np.testing.assert_array_equal(record.poses.numpy(), baseline.records[0].poses.numpy())


def test_analytic_urdf_without_tessellation(monkeypatch):
    import trimesh

    def unexpected(*args, **kwargs):
        pytest.fail("analytic collision geometry must not be tessellated")

    monkeypatch.setattr(trimesh.creation, "box", unexpected)
    robot = load_urdf("experiments/robot/fixtures/arm.urdf", analytic=True)
    model = robot.to_model()
    assert all(b.primitives and not len(b.points) for b in model.bodies)
    assert len(model.surface_triangles) == len(model.surface_edges) == 0


def test_legacy_analytic_routes(tmp_path):
    model = Model.load("experiments/contact/fixtures/throughput/g1.npz")
    path = tmp_path / "compact.npz"
    model.save(path)
    for scene in (model, Model.load(path)):
        assert not any(len(b.points) or len(b.triangles) for b in scene.bodies)
        assert len(scene.surface_triangles) == len(scene.surface_edges) == 0
        assert scene.soft_vertex_count == 0
        proxies, plane = scene.geometry_routes()
        assert len(proxies) == 33
        assert len(scene.rest) == len(plane) == 64
        routes = plane.numpy()
        np.testing.assert_array_equal(routes[proxies.numpy(), 0], np.arange(33))
        assert np.all(routes[:, 0] >= 0)


@pytest.mark.parametrize("forwarding", [False, True])
def test_empty_analytic_assembly_matches_disabled_after_reset(forwarding):
    from enjade.model.primitive import Primitive
    from enjade.solver.runtime import SolverSettings
    from solver_helpers import box

    bodies = [box(center=(x, 0., .021)) for x in (-.2, .2)]
    for b in bodies:
        b.primitives = (Primitive.sphere(.02),)
    model = Model.mesh([], bodies=bodies)
    model.planes = np.array([[0., 0., 1., 0.]], np.float32)
    cfg = SimulationCfg(dt=1/240, sweeps=5, solver=SolverSettings(residual_forwarding=forwarding))
    runs = []
    for enabled in (False, True):
        scene = model.clone()
        scene.contact.self_contact = enabled
        sim = Simulation(scene, num_envs=2, cfg=cfg)
        assert all(w.analytic_refresh and (w.contact_cache is not None) == enabled for w in sim.worlds)
        run = sim.capture_run(record=20)
        assert not run.launch(10).result()["error"]
        run.reset([0])
        assert not run.launch(10).result()["error"]
        runs.append(run)

    for index, frames in enumerate((11, 21)):
        a, b = (run.records[index] for run in runs)
        for field in ("poses", "positions", "reactions", "body_contacts"):
            expected, actual = (getattr(record, field)[:frames].numpy() for record in (a, b))
            np.testing.assert_array_equal(actual, expected)
        assert np.any(a.reactions[:frames].numpy()[..., 4] > 0)
