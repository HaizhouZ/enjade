import tempfile
import xml.etree.ElementTree as ET
from collections.abc import Callable
from operator import methodcaller
from pathlib import Path
from typing import TypedDict

import numpy as np
import pytest

from enjade import MeshCfg, SceneCfg, URDFCfg
from enjade.api.device_run import DeviceRunAlgo
from enjade.api.model import Model
from enjade.api.simulation import Simulation, SimulationCfg, SolverSettings
from enjade.api.world import World
from enjade.backend import runtime as gpu
from enjade.backend.aot.dispatch import dat_kernels
from enjade.core.data import IntegrationData
from enjade.core.fields.spec import Field
from enjade.core.layout.body_model import BodyModel
from enjade.core.layout.contact_data import ContactHistoryData, SearchData


class _PageValues(TypedDict):
    I: gpu.Tensor
    Dirty: gpu.Tensor
    Control: gpu.Tensor
    Counts: gpu.Tensor
    Heads: gpu.Tensor
    Lengths: gpu.Tensor
    Changed: gpu.Tensor
    Mask: gpu.Tensor
    Pages: gpu.Tensor
    Free: gpu.Tensor
    State: gpu.Tensor
    Failure: gpu.Tensor
    Raw: gpu.Tensor
    Queue: gpu.Tensor
    Canonical: gpu.Tensor
    Sizes: gpu.Tensor
    triangles: int
    capacity: int
    jobs: int


from enjade.execution.runtime_dat import (
    SearchCoverageAlgo,
    SearchPagesAlgo,
    SearchTreeAlgo,
)


def test_cache_dependency_mask():
    rng = np.random.default_rng(218)
    for vertices in (1, 31, 127, 128, 129, 1979, 8193):
        worlds = 3
        guard = np.zeros((worlds, 1, 2), np.int32)
        guard[:, 0, 0] = 1
        data = SearchData[gpu.Tensor]()
        data.saved_settings = gpu.zeros((worlds, 14))
        data.control = gpu.zeros((worlds, 6), dtype="int32")
        data.guard_partial = gpu.tensor(guard)
        data.Counts = gpu.zeros((worlds, 19), dtype="int32")
        data.vertex_dirty = gpu.zeros((worlds, vertices), dtype="int32")
        data.DependencyMask = gpu.zeros((worlds, 32), dtype="int32")
        empty = gpu.zeros(0, dtype="int32")
        history = ContactHistoryData[gpu.Tensor](
            keys=empty,
            ids=empty,
            weights=empty,
            data=empty,
            state=empty,
            seen=empty,
            free=empty,
            free_count=empty,
            previous=empty,
            control=gpu.zeros((worlds, 4), dtype="int32"),
            rows=empty,
            births=empty,
            order_rank=empty,
            corner_masks=empty,
            numeric_counts=empty,
            order_work=empty,
            order_offsets=empty,
            response_heads=empty,
            response_geometry=empty,
        )
        integration = IntegrationData[gpu.Tensor]()
        integration.integers = gpu.zeros((worlds, 256), dtype="int32")
        integration.status = gpu.zeros((worlds, 3), dtype="int32")
        integration.settings = gpu.zeros((worlds, 14))
        owner = SearchCoverageAlgo(data, integration=integration, history=history)
        publish = owner.bind_search(
            dat_kernels().coverage.kernel.coverage_publish, 0, owner.prepared
        )
        graph = gpu.Graph()
        graph.capture(publish)
        previous: gpu.Tensor | None = None
        previous_bits: np.ndarray | None = None
        for epoch in range(4):
            if epoch == 2:
                previous = data.DependencyMask
                previous_bits = previous.numpy()
                data.DependencyMask = gpu.zeros_like(previous)
                graph = gpu.Graph()
                graph.capture(publish)
            dirty = rng.integers(0, 2, (worlds, vertices), dtype=np.int32)
            dirty[0] = epoch % 2
            data.vertex_dirty.copy_(dirty)
            graph.replay()
            if epoch == 2:
                assert previous is not None and previous_bits is not None
                np.testing.assert_array_equal(previous.numpy(), previous_bits)
            actual = data.DependencyMask.numpy().view(np.uint32)
            expected = np.zeros((worlds, 32), np.uint32)
            for w in range(worlds):
                for v in np.flatnonzero(dirty[w]):
                    bucket = int(v) * 1024 // vertices
                    expected[w, bucket // 32] |= np.uint32(1 << (bucket % 32))
            np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("recycled", [None, 0, 2])
def test_cache_publication(recycled: int | None):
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
        rows: list[tuple[int, int, int]] = []
        for primary, count in enumerate(counts[w]):
            for ordinal in range(count):
                secondary = (
                    (ordinal * 31 + w) % vertices if primary < 2 else ordinal % 2
                )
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
    values: _PageValues = {
        "I": gpu.tensor(integers),
        "Dirty": gpu.zeros((worlds, vertices), dtype="int32"),
        "Control": gpu.tensor(control),
        "Counts": gpu.tensor(counts),
        "Heads": gpu.full((worlds, groups), -1, dtype="int32"),
        "Lengths": gpu.zeros((worlds, groups), dtype="int32"),
        "Changed": gpu.tensor(changed),
        "Mask": gpu.full((worlds, groups, 32), -1, dtype="int32"),
        "Pages": gpu.zeros((worlds, pages, 3), dtype="int32"),
        "Free": gpu.tensor(free),
        "State": gpu.tensor(
            np.tile(np.array([pages, recycled or 0, 0], np.int32), (worlds, 1))
        ),
        "Failure": gpu.zeros((worlds, 3), dtype="int32"),
        "Raw": gpu.tensor(raw),
        "Queue": gpu.tensor(queue),
        "Canonical": gpu.zeros((worlds, pages * 16, 4), dtype="int32"),
        "Sizes": gpu.zeros((worlds, 2), dtype="int32"),
        "triangles": 2,
        "capacity": capacity,
        "jobs": 2,
    }
    owner = SearchPagesAlgo.__new__(SearchPagesAlgo)
    owner.pages = SearchData[gpu.Tensor]()
    owner.integration = IntegrationData[gpu.Tensor]()
    owner.integration.integers, owner.integration.status = (
        values["I"],
        values["Failure"],
    )
    owner.integration.positions = gpu.zeros((worlds, vertices, 3))
    owner.pages.control, owner.pages.vertex_dirty = values["Control"], values["Dirty"]
    owner.pages.triangles, owner.pages.capacity = (
        values["triangles"],
        values["capacity"],
    )
    owner.pages.Raw, owner.pages.Queue = values["Raw"], values["Queue"]
    owner.pages.Counts, owner.pages.Sizes = values["Counts"], values["Sizes"]
    owner.pages.Canonical, owner.pages.Heads = values["Canonical"], values["Heads"]
    owner.pages.Lengths, owner.pages.Mask = values["Lengths"], values["Mask"]
    owner.pages.Changed, owner.pages.Pages = values["Changed"], values["Pages"]
    owner.pages.Free, owner.pages.State = values["Free"], values["State"]
    owner.pages.DependencyMask = gpu.zeros((worlds, 32), dtype="int32")
    owner.pages.node_dirty = gpu.zeros((worlds, vertices), dtype="int32")
    calls = (
        owner.bind_search(dat_kernels().pages.kernel.group_prefix_tiles),
        owner.bind_search(
            dat_kernels().pages.kernel.group_prefix_offsets,
            owner.pages.capacity,
            owner.pages.triangles,
        ),
        owner.bind_search(
            dat_kernels().pages.kernel.group_scatter,
            values["jobs"],
            owner.pages.triangles,
        ),
    )
    graph = gpu.Graph()

    def record_commands():
        for call in calls:
            call()

    graph.capture(record_commands)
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
            np.testing.assert_array_equal(
                canonical[w, page * 16 + ordinal % 16], raw[w, row]
            )


def test_collision_options():
    dt, frames = 1 / 120, 10
    body = BodyModel(
        np.empty((0, 3), np.float32),
        np.empty((0, 3), np.int32),
        1,
        np.eye(3),
        translation=(0, 0, 1),
    )
    model = SceneCfg(obstacles=(body,)).to_model()
    simulation = Simulation(model, num_envs=2, cfg=SimulationCfg(dt=dt, sweeps=5))
    run = simulation.capture_run(record=frames)
    run.launch(frames)
    assert run.result()["error"] == 0
    expected_z = 1 - 9.81 * dt**2 * frames * (frames + 1) / 2
    for world in simulation.worlds:
        np.testing.assert_allclose(
            world.body_pose.numpy(expected=np.float32)[0, 2], expected_z, atol=3e-6
        )
        np.testing.assert_allclose(
            world.body_velocity.numpy(expected=np.float32)[0, 2],
            -9.81 * dt * frames,
            atol=5e-5,
        )
        assert world.n == 0
    assert all(record.positions.shape == (frames + 1, 0, 3) for record in run.records)
    assert run.reset([0]).result()["error"] == 0
    np.testing.assert_allclose(
        simulation.worlds[0].body_pose.numpy(expected=np.float32)[0, 2], 1
    )
    np.testing.assert_allclose(
        simulation.worlds[1].body_pose.numpy(expected=np.float32)[0, 2],
        expected_z,
        atol=3e-6,
    )
    vertices = np.array(
        [[0, 0, 0], [0.01, 0, 0], [0, 0.01, 0], [0, 0, 0.01]], dtype=np.float32
    )
    surface = BodyModel(
        vertices,
        np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]], dtype=np.int32),
        1,
        np.eye(3),
        translation=(1, 0, 1),
    )
    for bodies in ([body, surface], [surface, body]):
        mixed = SceneCfg(obstacles=tuple(bodies)).to_model()
        mixed.contact.self_contact = False
        sim = Simulation(mixed, cfg=SimulationCfg(dt=dt, sweeps=5))
        execution = sim.capture_run()
        execution.launch(frames)
        assert execution.result()["error"] == 0
        np.testing.assert_allclose(
            sim.worlds[0].body_pose.numpy(expected=np.float32)[:, 2],
            expected_z,
            atol=3e-6,
        )
    with tempfile.TemporaryDirectory() as directory:
        directory = Path(directory)
        root = ET.parse("experiments/robot/fixtures/arm.urdf").getroot()
        for link in root.findall("link"):
            for collision in link.findall("collision"):
                link.remove(collision)
        path = directory / "empty.urdf"
        path.write_text(ET.tostring(root, encoding="unicode"))
        model = SceneCfg(robot=URDFCfg(path=path, self_collision=False)).to_model()
        assert len(model.bodies) == 2 and all(len(b.points) == 0 for b in model.bodies)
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
        assert np.isfinite(world.body_pose.numpy(expected=np.float32)).all()


def test_bvh8_grow_shared_and_sparse():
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
        wide = np.full((worlds, nn, 2, 8), -1, np.int32)
        wide[:, 0, 0, ::2] = [2, 3, 5, 6]
        wide = gpu.tensor(wide)
        parent = gpu.tensor(
            np.tile([-1, -1, 0, 0, -1, 0, 0], (worlds, 1)).astype(np.int32)
        )
        levels = gpu.zeros((worlds, 1), dtype="int32")
        for kind in (0, 1):
            for curved in (False, True):
                bounds = gpu.empty((worlds * nn, 2, 3), device="cuda")
                bounds[:, 0] = float("inf")
                bounds[:, 1] = -float("inf")
                q = gpu.tensor(
                    rng.standard_normal(size=(worlds * n, 3)).astype(np.float32)
                )
                for step in range(8):
                    delta_host = (
                        rng.standard_normal((worlds, n, 4 if curved else 3)) * 0.05
                    ).astype(np.float32)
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
                    for (
                        small,
                        target_bounds,
                        target_flags,
                        target_sizes,
                        target_dop,
                    ) in (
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
                        owner.data = SearchData[gpu.Tensor]()
                        owner.data.control = control
                        owner.data.vertex_dirty = dirty
                        owner.data.node_dirty = target_flags
                        owner.data.query_sizes = target_sizes
                        owner.data.search_delta = delta
                        owner.data.slack = 0.01
                        owner.integration = IntegrationData[gpu.Tensor]()
                        owner.integration.integers = integer
                        owner.integration.positions = q.view(worlds, n, 3)
                        if small:
                            owner.Wide = wide
                            owner.Levels = levels
                            owner.LevelRanges = gpu.tensor([[1, 0]], dtype="int32")
                            owner.integration.scalars = gpu.zeros((worlds, 1))
                            call = owner.bind_search(
                                dat_kernels().refit.kernel.refit_wide(
                                    kind, curved, False, False, False
                                ),
                                owner.node_offset,
                                owner.data.slack,
                                0,
                            )
                        else:
                            call = owner.bind_search(
                                dat_kernels().refit.kernel.grow_ancestors(
                                    kind, curved, False
                                ),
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
                    np.testing.assert_array_equal(dop.numpy(), dop2.numpy())
                    np.testing.assert_array_equal(sizes.numpy(), s2.numpy())
                    assert not s2.numpy().any()
                    if step == 7:
                        np.testing.assert_array_equal(f2.numpy()[:, 2:], 0)
                        np.testing.assert_array_equal(dop2.numpy(), 0)
                    q.copy_(q.numpy() + delta.numpy()[:, :, :3].reshape(-1, 3))


def test_soft_self_contact_roundtrip_and_components(tmp_path: Path):
    from enjade.api.model import ContactSettings

    assert ContactSettings().soft_self_contact is True
    with pytest.raises(ValueError, match="soft_self_contact"):
        methodcaller("__call__", soft_self_contact=1)(ContactSettings).validate()

    # Two disconnected tetrahedra, each with an independent component ID.
    tet = np.array([[0, 0, 0], [0.03, 0, 0], [0, 0.03, 0], [0, 0, 0.03]])
    model = SceneCfg(
        fem=MeshCfg(
            positions=np.vstack([tet, tet + [0.1, 0, 0]]),
            tets=[[0, 1, 2, 3], [4, 5, 6, 7]],
            pinned=[0],
        ),
        contact=ContactSettings(soft_self_contact=False),
    ).to_model()
    path = tmp_path / "tet.npz"
    model.save(path)
    restored = Model.load(path)
    assert restored.contact.soft_self_contact is False
    assert isinstance(restored.data.particle_flags, np.ndarray)
    original = restored.data.particle_flags.copy()
    sim = Simulation(restored)
    w = sim.world
    offset = w.header[Field.particle_flags]
    packed = w.integers[offset : offset + 8].numpy(expected=np.int32)
    np.testing.assert_array_equal(packed & 3, original)
    np.testing.assert_array_equal(packed >> 2, [1] * 4 + [5] * 4)
    np.testing.assert_array_equal(restored.data.particle_flags, original)


def test_tet_surface_self_contact_excludes_interior_vertex():
    from enjade.api.model import ContactSettings

    # The centroid is connected to all four surface faces, but is not on
    # any exterior face. It must never be emitted as a VT query.
    vertices = np.array(
        [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [0.25, 0.25, 0.25]]
    )
    model = SceneCfg(
        fem=MeshCfg(
            positions=vertices,
            tets=[[4, 1, 2, 3], [0, 4, 2, 3], [0, 1, 4, 3], [0, 1, 2, 4]],
        ),
        contact=ContactSettings(soft_self_contact=True),
    ).to_model()
    np.testing.assert_array_equal(model.collision_vertex_mask.numpy(), [1, 1, 1, 1, 0])
    tri, edges = model.collision_surfaces()
    assert len(tri) == 4 and len(edges) == 6
    assert isinstance(tri, gpu.Tensor) and isinstance(edges, gpu.Tensor)
    assert (
        np.max(tri.numpy(expected=np.int32))
        == np.max(edges.numpy(expected=np.int32)[:, 2:])
        == 3
    )


@pytest.mark.parametrize("enabled", [False, True])
def test_soft_self_contact_keeps_inter_mesh_pairs(enabled: bool):
    from enjade.api.model import ContactSettings

    # A folded strip places vertex 3 close to the opposite triangle.
    # An independent third triangle must remain eligible in both modes.
    vertices = np.array(
        [
            [0, 0, 0],
            [0.04, 0, 0],
            [0, 0.04, 0],
            [0.01, 0.01, 0.0007],
            [0.005, 0.005, -0.0007],
            [0.015, 0.005, -0.0007],
            [0.005, 0.015, -0.0007],
        ],
        np.float32,
    )
    model = SceneCfg(
        fem=MeshCfg(
            positions=vertices,
            triangles=[[0, 1, 2], [2, 1, 3], [4, 5, 6]],
            collision_thickness=0.00005,
        ),
        contact=ContactSettings(soft_self_contact=enabled, margin=0.002, capacity=256),
    ).to_model()
    sim = Simulation(model, cache_capacity=512)
    solver = sim.execution.solvers[0]
    sim.step()
    candidates = solver.dat.candidates.I[0].numpy(expected=np.int32)
    count = int(candidates[Field.candidate_count])
    start = int(candidates[Field.dat_candidates])
    pairs = candidates[start : start + count * 5].reshape(-1, 5)[:, 1:]
    assert all(len(set(pair)) == 4 for pair in pairs)
    assert np.any((pairs < 4).any(axis=1) & (pairs >= 4).any(axis=1))
    assert bool((pairs < 4).all(axis=1).any()) == enabled


def test_single_triangle_has_no_internal_refit_levels():
    points = np.array([[0.0, 0.0, 0.2], [0.1, 0.0, 0.2], [0.0, 0.1, 0.2]], np.float32)
    model = SceneCfg(
        fem=MeshCfg(
            positions=points,
            triangles=np.array([[0, 1, 2]], np.int32),
            collision_thickness=0.0005,
        )
    ).to_model()
    model.contact.self_contact = True
    sim = Simulation(model, cfg=SimulationCfg(dt=1 / 120, sweeps=2))
    assert sim.world.tree_specs[0] == (0, 1, (1,))
    run = sim.capture_run()
    assert run.launch(2).result()["error"] == 0


def test_hybrid_anchor_initializes_incremental_leaf_bounds():
    """Final spatial binding must not redirect the next frame's anchor refit."""
    from solver_helpers import cloth

    model = cloth(9, pinned=False, ground=False)
    model.contact.self_contact = True
    sim = Simulation(model, cfg=SimulationCfg(dt=1 / 60, sweeps=2), cache_capacity=8192)
    owner = sim.execution.solvers[0]
    assert sim.world.contact_schedule is not None
    stages = sim.world.contact_schedule.stages
    trees = stages["anchor"].trees
    assert owner.final_accept is not None and len(trees) == 2
    for anchor, terminal in zip(trees, stages["terminal"].trees, strict=True):
        assert anchor.Dop.data_ptr() != terminal.Dop.data_ptr()
        assert not hasattr(terminal, "Parents")
        assert terminal.Levels.data_ptr() == anchor.Levels.data_ptr()
    # Unchanged VT and EE leaves retain their frame-start projections on grow.
    for tree in trees:
        tree.Dop.fill_(float("nan"))
    owner.begin_frame()
    for tree in trees:
        bounds = tree.Dop.numpy(expected=np.float32)
        assert np.isfinite(bounds).all()
        assert (bounds[..., 0] <= bounds[..., 1]).all()


def test_hybrid_terminal_reuses_selected_kernel_library(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    from solver_helpers import cloth

    from enjade.backend.aot.dispatch import artifact_directory, runtime_library

    # Simulate an installation with the PCG runtime and CuTe kernels in separate roots.
    (tmp_path / "pcg_artifacts").symlink_to(
        artifact_directory("pcg_artifacts").resolve(), target_is_directory=True
    )
    monkeypatch.setenv("VERTEX_KERNEL_LIBRARY", str(runtime_library().directory))
    monkeypatch.setenv("VERTEX_NATIVE_DIR", str(tmp_path))
    model = cloth(9, pinned=False, ground=False)
    model.contact.self_contact = True
    sim = Simulation(
        model, num_envs=2, cfg=SimulationCfg(dt=1 / 60, sweeps=2), cache_capacity=8192
    )
    assert all(owner.final_accept is not None for owner in sim.execution.solvers)
    result = sim.capture_run().launch(2).result()
    assert result["completed"] == 2 and result["error"] == 0


def test_packed_collision_vertices_are_a_permutation():
    from enjade.backend.aot.dispatch import programs
    from enjade.core import prepare

    for n in (1, 129, 1138):
        for mask in (np.ones(n), np.zeros(n), np.arange(n) % 13 == 0):
            flags = gpu.tensor(mask.astype(np.int32))
            prefix = prepare.scan(flags)
            order = gpu.full(n, -1, dtype=gpu.int32)
            count = gpu.zeros(4, dtype=gpu.int32)
            programs().core.layout.mesh_init.kernel.pack_vertices(
                flags.as_cute(0),
                prefix.as_cute(0),
                order.as_cute(0),
                count.as_cute(0),
                0,
                gpu.current_stream().native_handle,
            )
            ids = order.numpy()
            assert count[0].item() == int(mask.sum())
            np.testing.assert_array_equal(ids[: int(mask.sum())], np.flatnonzero(mask))
            np.testing.assert_array_equal(np.sort(ids), np.arange(n))


@pytest.mark.parametrize("count", [2, 7, 8, 9, 33, 65, 129, 257])
def test_bvh8_refit_matches_binary_union(count: int, monkeypatch: pytest.MonkeyPatch):
    from solver_helpers import box

    from enjade.core.geometry.bvh import SegmentBounds
    from enjade.core.layout.primitive import Primitive

    bodies = [box(center=(x, 0.0, 0.5)) for x in (-0.0201, 0.0201)]
    for i, body in enumerate(bodies):
        body.primitives = tuple(
            Primitive.sphere(0.02, translation=(0.0, 0.07 * j, 0.0))
            for j in range((count + i) // 2)
        )
    cfg = SimulationCfg(dt=1 / 240, sweeps=5)
    sim = Simulation(SceneCfg(obstacles=tuple(bodies)).to_model(), num_envs=2, cfg=cfg)
    dat = sim.execution.solvers[0].dat
    data = dat.search_data
    shared = SearchTreeAlgo(data, 0, 0, integration=dat.integration)
    global_tree = SearchTreeAlgo(data, 0, 0, integration=dat.integration)
    global_tree.Bounds = shared.Bounds.clone()
    assert shared.fits_shared()
    shared_reset, shared_grow = shared.bind(True, terminal=False)
    monkeypatch.setattr(global_tree, "fits_shared", lambda: False)
    global_reset, global_grow = global_tree.bind(True, terminal=False)

    # Walk the original topology independently of the packed refit levels.
    nodes = shared.Tree.numpy(expected=np.int32)[0]
    visited: list[int] = []
    pending: list[tuple[int, int]] = [(0, 0)]
    while pending:
        node, depth = pending.pop()
        if nodes[node, 3] >= 0 or depth % 3 == 0:
            visited.append(node)
        if nodes[node, 3] < 0:
            pending.extend((int(child), depth + 1) for child in nodes[node, :2])
    if count == 33:
        assert len(visited) == 33 + 8 + 1
    assert shared.Levels.shape[1] == len(visited) - count
    leaves = shared.Leaf.numpy(expected=np.int32)[0]
    parents = global_tree.Parents.numpy(expected=np.int32)[0]
    assert parents[0] == -1
    assert set(np.flatnonzero(parents >= 0)) == set(visited) - {0}
    assert set(parents[parents >= 0]) == set(visited) - set(leaves)

    def snapshot(tree: SearchTreeAlgo, stages: tuple[Callable[[], object], ...]):
        data.node_dirty.zero_()
        data.query_sizes.fill_(9)
        refit, query, _ = stages
        refit()
        assert not data.query_sizes.numpy().any()
        query()
        size = int(data.query_sizes.numpy()[0])
        pairs = sorted(data.query_rows.numpy()[0, :size].tolist())
        return (
            tree.Bounds.numpy()[0, visited],
            tree.Dop.numpy(),
            data.node_dirty.numpy()[0, visited],
            pairs,
        )

    rng = np.random.default_rng(2026)
    positions = dat.integration.positions.numpy()
    q = positions.copy()
    delta = np.zeros_like(data.search_delta.numpy())
    data.control.zero_()
    data.control[:, 0] = 1
    for step in range(5):
        reset = step in (0, 4)
        dirty = np.zeros((1, count), np.int32)
        if step == 1:
            dirty[0, -1] = 1
        elif step == 2:
            dirty[0] = rng.integers(0, 2, count)
        if reset:
            q = positions.copy()
        else:
            q += dirty[..., None] * rng.uniform(-0.01, 0.01, q.shape)
        delta[:, :, 4:7], delta[:, :, 7:10] = q - 0.02, q + 0.02
        delta[:, :, SegmentBounds.start : SegmentBounds.end] = q
        delta[:, :, SegmentBounds.end : SegmentBounds.radius] = q
        delta[:, :, SegmentBounds.radius] = 0.02
        data.search_delta.copy_(delta)
        data.vertex_dirty.copy_(dirty)
        data.control[:, 5] = int(reset)
        expected = snapshot(global_tree, global_reset if reset else global_grow)
        observed = snapshot(shared, shared_reset if reset else shared_grow)
        # Use the binary preorder, independent of both eight-way reduction
        # and sparse propagation. The leaf ID equals the sphere index here.
        boxes = global_tree.Bounds.numpy()[0]
        flags = np.zeros(len(nodes), np.int32)
        flags[leaves] = dirty[0, nodes[leaves, 3]]
        for node in reversed(range(len(nodes))):
            a, b, _, primitive = nodes[node]
            if primitive < 0:
                boxes[node, 0] = np.minimum(boxes[a, 0], boxes[b, 0])
                boxes[node, 1] = np.maximum(boxes[a, 1], boxes[b, 1])
                flags[node] = flags[a] | flags[b]
        np.testing.assert_array_equal(observed[0], boxes[visited])
        np.testing.assert_array_equal(observed[2], flags[visited])
        if reset:
            assert expected[-1]
        for a, b in zip(observed, expected, strict=True):
            np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize("sweeps", [1, 2, 5])
@pytest.mark.parametrize("affine", [False, True])
def test_analytic_grid_contacts_and_subset_reset(affine: bool, sweeps: int):
    from solver_helpers import box

    from enjade.core.layout.primitive import Primitive

    # Separate groups of near-touching shapes with one excluded pair.
    bodies: list[BodyModel] = []
    for i in range(8):
        for j in range(2):
            b = box(center=(0.0402 * j, 0.2 * i, 0.5))
            b.primitives = (
                Primitive.capsule(0.02, 0.01) if j else Primitive.sphere(0.02),
            )
            bodies.append(b)
    model = SceneCfg(obstacles=tuple(bodies)).to_model()
    model.data.excluded_body_pairs = np.array([[0, 1]], np.int32)
    cfg = SimulationCfg(
        dt=1 / 240, sweeps=sweeps, solver=SolverSettings(affine_bodies=affine)
    )
    sim = Simulation(model, num_envs=2, cfg=cfg)
    ref = Simulation(model, cfg=cfg)
    assert ref.world.contact_grid is None
    reports = sim.execution_report()
    for r in reports:
        if "contact_models" not in r:
            raise KeyError("contact_models")
    assert all(
        r["contact_models"] == {"analytic": "candidate"}
        for r in reports
        if "contact_models" in r
    )
    for solver in sim.execution.solvers:
        assert solver.dat.search_data.capacity == 128  # All 120 unordered pairs fit.
    for world in sim.worlds:
        assert world.contact_grid and world.contact_schedule is None
    run, baseline = sim.capture_run(record=6), ref.capture_run(record=6)

    def snapshot(w: World[gpu.Tensor]) -> dict[str, np.typing.NDArray[np.number]]:
        data = w.contact_snapshot(forces_only=True)
        return {name: data[name] for name in ("keys", "ids", "normals", "lam")}

    expected: list[dict[str, np.typing.NDArray[np.number]]] = []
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
            run.records[i].poses[:length].numpy(),
            baseline.records[0].poses[:length].numpy(),
        )


@pytest.mark.parametrize("rotating", [False, True])
@pytest.mark.parametrize("passes,forwarding", [(8, True), (1, False)])
@pytest.mark.parametrize("affine", [False, True])
@pytest.mark.parametrize("linesearch", [False, True])
def test_round_shapes_contact_transitions(
    affine: bool, rotating: bool, passes: int, forwarding: bool, linesearch: bool
):
    from solver_helpers import box

    from enjade.core.layout.primitive import Primitive

    a = box(center=(-0.05, 0.0, 0.5))
    b = box(center=(0.05, 0.0, 0.5))
    a.primitives = (Primitive.sphere(0.02),)
    b.primitives = (Primitive.capsule(0.02, 0.03),)
    assert isinstance(a.velocity, np.ndarray) and isinstance(b.velocity, np.ndarray)
    a.velocity[0], b.velocity[0] = 1.5, -1.5
    bodies = [a, b]
    if rotating:
        assert isinstance(b.angular_velocity, np.ndarray)
        b.angular_velocity[1] = 4.0
        far = box(center=(2.0, 0.0, 0.5))
        # Cover multiple proxy warps and a second tile of contact slots.
        far.primitives = tuple(
            Primitive.sphere(0.02, translation=(0.0, 0.06 * i, 0.0)) for i in range(128)
        )
        bodies.insert(0, far)
    model = SceneCfg(obstacles=tuple(bodies)).to_model()
    cfg = SimulationCfg(
        dt=1 / 240,
        sweeps=5,
        gravity=(0.0, 0.0, 0.0),
        solver=SolverSettings(
            affine_bodies=affine,
            dat_max_passes=passes,
            residual_forwarding=forwarding,
            linesearch=linesearch,
        ),
    )
    sim = Simulation(model, num_envs=2, cfg=cfg)
    reference = Simulation(model, cfg=cfg)
    run = sim.capture_run(record=16)
    native = reference.capture_run(record=16)
    seen: list[int] = []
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
        np.testing.assert_array_equal(
            record.poses.numpy(), native.records[0].poses.numpy()
        )
        np.testing.assert_array_equal(
            record.positions.numpy(), native.records[0].positions.numpy()
        )
    assert seen[0] == 0 and max(seen)
    # In 6D rotation sustains contact. The deformable affine pair rebounds.
    assert bool(seen[-1]) == (rotating and not affine)
    for report in sim.execution_report():
        if "cache" not in report:
            raise KeyError("cache")
        reused, rebuilt = report["cache"]
        assert reused + rebuilt == 16 * (cfg.sweeps + 1)
        assert reused > 0


@pytest.mark.parametrize("affine", [False, True])
def test_cached_rigid_response_strides_past_one_block(affine: bool):
    from solver_helpers import box

    from enjade.core.layout.primitive import Primitive

    # Each sphere has twelve near neighbours on the opposite body.
    # All 144 pairs fit in the buffer but exceed a single 128-thread block.
    bodies = [box(center=(x, 0.0, 0.5)) for x in (0.0, 0.0402)]
    for body in bodies:
        body.primitives = tuple(
            Primitive.sphere(0.02, translation=(0.0, i * 2e-5, 0.0)) for i in range(12)
        )
    model = SceneCfg(obstacles=tuple(bodies)).to_model()
    cfg = SimulationCfg(
        dt=1 / 240,
        sweeps=2,
        gravity=(0.0, 0.0, 0.0),
        solver=SolverSettings(affine_bodies=affine),
    )
    sim = Simulation(model, num_envs=2, cfg=cfg)
    ref = Simulation(model, cfg=cfg)
    assert all(
        w.contact_cache is not None and w.contact_cache.response_grid == 1
        for w in sim.worlds
    )
    for scene in (ref, sim):
        assert scene.capture_run().launch(1).result()["error"] == 0
    expected = ref.world.contact_snapshot(forces_only=True)
    assert len(expected["keys"]) == 144
    assert np.any(expected["lam"])
    for world in sim.worlds:
        actual = world.contact_snapshot(forces_only=True)
        for key in ("keys", "normals", "lam"):
            np.testing.assert_array_equal(actual[key], expected[key])


@pytest.mark.parametrize("affine", [False, True])
@pytest.mark.parametrize("slack", [0.0, 0.01])
def test_cached_capsule_projection_rejects_overlapping_boxes(
    affine: bool, slack: float
):
    from solver_helpers import box

    from enjade.core.layout.primitive import Primitive

    c = np.sqrt(0.5)
    rotation = ((c, 0.0, c), (0.0, 1.0, 0.0), (-c, 0.0, c))
    bodies: list[BodyModel] = []
    for x in (0.0, 0.07):
        b = box(center=(x, 0.0, 0.5))
        b.primitives = (Primitive.capsule(0.02, 0.09, rotation=rotation),)
        bodies.append(b)
    model = SceneCfg(obstacles=tuple(bodies)).to_model()
    cfg = SimulationCfg(
        dt=1 / 240,
        sweeps=5,
        gravity=(0.0, 0.0, 0.0),
        solver=SolverSettings(affine_bodies=affine),
    )
    sim = Simulation(model, num_envs=2, cfg=cfg, cache_slack=slack)
    ref = Simulation(model, cfg=cfg)
    for run in (ref, sim):
        assert run.capture_run().launch(2).result()["error"] == 0
    assert ref.execution.solvers[0].dat.search_data.Sizes.numpy()[0, 0] > 0
    for solver in sim.execution.solvers:
        # Slack can keep a separated pair in the reusable pages. The
        # current capsule axes must still reject it before narrow phase.
        assert solver.dat.search_data.State.numpy()[0, 2] == int(slack > 0)
        assert not solver.dat.search_data.Sizes.numpy().any()
    for report in sim.execution_report():
        if "cache" not in report:
            raise KeyError("cache")
        assert report["cache"] == [11, 1]


@pytest.mark.parametrize("affine", [False, True])
@pytest.mark.parametrize("slack", [0.0, 0.001, 0.01])
def test_partial_bvh_update_retains_other_contacts(slack: float, affine: bool):
    from solver_helpers import box

    from enjade.core.layout.primitive import Primitive

    # The first two bodies stay in contact while the last one crosses the
    # entire initial gap in a single proposal. Only its subtree moves.
    bodies: list[BodyModel] = []
    for x, y in ((0.0, 0.0), (0.0402, 0.0), (0.0, 0.3), (0.1, 0.3)):
        body = box(center=(x, y, 0.5))
        body.primitives = (Primitive.sphere(0.02),)
        bodies.append(body)
    assert isinstance(bodies[-1].velocity, np.ndarray)
    bodies[-1].velocity[0] = -18.0
    model = SceneCfg(obstacles=tuple(bodies)).to_model()
    cfg = SimulationCfg(
        dt=1 / 240,
        sweeps=5,
        gravity=(0.0, 0.0, 0.0),
        solver=SolverSettings(affine_bodies=affine),
    )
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
        np.testing.assert_array_equal(
            record.poses.numpy(), baseline.records[0].poses.numpy()
        )


def test_analytic_urdf_without_tessellation(monkeypatch: pytest.MonkeyPatch):
    import trimesh

    def unexpected(*args: object, **kwargs: object) -> None:
        pytest.fail("analytic collision geometry must not be tessellated")

    monkeypatch.setattr(trimesh.creation, "box", unexpected)
    model = SceneCfg(
        robot=URDFCfg(path="experiments/robot/fixtures/arm.urdf", analytic=True)
    ).to_model()
    assert all(b.primitives and not len(b.points) for b in model.bodies)
    assert len(model.surface_triangles) == len(model.surface_edges) == 0


def test_legacy_analytic_routes(tmp_path: Path):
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
        routes = plane.numpy(expected=np.int32)
        np.testing.assert_array_equal(
            routes[proxies.numpy(expected=np.int32), 0], np.arange(33)
        )
        assert np.all(routes[:, 0] >= 0)


@pytest.mark.parametrize("forwarding", [False, True])
@pytest.mark.parametrize("affine", [False, True])
def test_empty_analytic_assembly_matches_disabled_after_reset(
    affine: bool, forwarding: bool
):
    from solver_helpers import box

    from enjade.core.layout.primitive import Primitive

    bodies = [box(center=(x, 0.0, 0.021)) for x in (-0.2, 0.2)]
    for b in bodies:
        b.primitives = (Primitive.sphere(0.02),)
    model = SceneCfg(obstacles=tuple(bodies)).to_model()
    model.planes = np.array([[0.0, 0.0, 1.0, 0.0]], np.float32)
    cfg = SimulationCfg(
        dt=1 / 240,
        sweeps=5,
        solver=SolverSettings(affine_bodies=affine, residual_forwarding=forwarding),
    )
    runs: list[DeviceRunAlgo] = []
    for enabled in (False, True):
        scene = model.clone()
        scene.contact.self_contact = enabled
        sim = Simulation(scene, num_envs=2, cfg=cfg)
        assert all(
            w.analytic_refresh and (w.contact_cache is not None) == enabled
            for w in sim.worlds
        )
        run = sim.capture_run(record=20)
        assert not run.launch(10).result()["error"]
        run.reset([0])
        assert not run.launch(10).result()["error"]
        runs.append(run)

    for index, frames in enumerate((11, 21)):
        a, b = (run.records[index] for run in runs)
        for field in ("poses", "positions", "reactions", "body_contacts"):
            expected, actual = (
                getattr(record, field)[:frames].numpy() for record in (a, b)
            )
            np.testing.assert_array_equal(actual, expected)
        assert np.any(a.reactions[:frames].numpy(expected=np.float32)[..., 4] > 0)
