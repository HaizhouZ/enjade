from functools import partial

import numpy as np
import pytest

from enjade.api.world import World
from enjade.backend import runtime as gpu
from enjade.backend.aot.dispatch import programs
from enjade.core.data import IntegrationData
from enjade.core.fields.spec import Field
from enjade.core.layout.assembly_data import PlaneStateData
from enjade.core.layout.contact_data import (
    ContactCandidatesData,
    DATIterationData,
    SearchData,
)
from enjade.core.layout.rigid_data import RigidBodyStateData
from enjade.core.state import Lifetime
from enjade.execution.runtime_dat import DATRefinementAlgo


def _host_numeric(
    tensor: gpu.Tensor,
) -> np.typing.NDArray[np.int32] | np.typing.NDArray[np.float32]:
    if tensor.dtype == gpu.int32:
        return tensor.numpy(expected=np.int32)
    return tensor.numpy(expected=np.float32)


def _check_dat_prepare(worlds: int):
    n, bodies, ni, original_ni, nf = 8, 1, 1364236, 53516, 69716
    integers = gpu.zeros((worlds, ni), dtype=gpu.int32)
    integers[:, Field.vertex_body] = 64
    integers[:, 64 : 64 + n] = 0
    integers[:, Field.reference] = 64
    integers[:, Field.dat_gamma] = 100
    scalars = gpu.zeros((worlds, nf))
    scalars[:, 100] = 0.85
    curve = gpu.zeros((worlds, n, 5))
    for w in range(worlds):
        for v in range(n):
            scalars[w, 64 + 3 * v + 2] = 0.01 * (v + 1)
            curve[w, v, 2] = -0.1 * (w + 1)
            curve[w, v, 3] = 0.03 * (v + 1)
    table = gpu.zeros((worlds, 1, 22))
    table[:, 0, 2] = 1
    state = DATRefinementAlgo.__new__(DATRefinementAlgo)
    state.integration = IntegrationData()
    state.integration.integers = gpu.ones((worlds, original_ni), dtype=gpu.int32)
    state.integration.scalars = scalars
    state.integration.positions = gpu.zeros((worlds, n, 3))
    state.integration.displacement = gpu.zeros((worlds, n, 3))
    state.integration.factors = gpu.zeros((worlds, n))
    state.integration.status = gpu.ones((worlds, 3), dtype=gpu.int32)
    state.candidates = ContactCandidatesData(
        integers,
        gpu.empty((worlds, 0, 10)),
        gpu.empty((worlds, 0, 8)),
        gpu.empty((worlds, 0), dtype=gpu.int32),
        gpu.zeros((worlds,), dtype=gpu.int32),
    )
    state.iteration = DATIterationData()
    state.iteration.Previous = gpu.zeros((worlds, n + bodies))
    state.iteration.Next = gpu.zeros((worlds, n + bodies))
    state.iteration.Caps = gpu.zeros((worlds, n + bodies))
    state.body = RigidBodyStateData.__new__(RigidBodyStateData)
    state.body.curve = curve
    state.body.factor = gpu.zeros((worlds, bodies))
    state.body.anchor = gpu.zeros((worlds, bodies, 7))
    state.body.motion = gpu.zeros((worlds, bodies, 6))
    state.plane_data = PlaneStateData()
    state.plane_data.table = table
    state.plane_count = 1
    state.search_data = SearchData()
    state.search_data.Sizes = gpu.ones((worlds, 2), dtype=gpu.int32)
    kernels = programs().solver.hybrid_dat.refinement.kernel
    initialize = partial(
        kernels.initialize_dat,
        state.candidates.ActiveCount.as_cute(),
        state.integration.integers.as_cute(),
        state.integration.status.as_cute(),
        state.iteration.Caps.as_cute(),
        state.iteration.Next.as_cute(),
        state.iteration.Previous.as_cute(),
        state.search_data.Sizes.as_cute(),
        gpu.current_stream().native_handle,
    )
    planes = partial(
        kernels.planes(False),
        state.body.anchor.as_cute(),
        state.body.curve.as_cute(),
        state.body.motion.as_cute(),
        state.candidates.I.as_cute(),
        state.integration.displacement.as_cute(),
        state.integration.scalars.as_cute(),
        state.plane_data.table.as_cute(),
        state.iteration.Caps.as_cute(),
        state.iteration.Next.as_cute(),
        state.plane_count,
        bodies,
        0,
        state.integration.factors.shape[1],
        gpu.current_stream().native_handle,
    )
    publish = partial(
        kernels.publish,
        state.body.factor.as_cute(),
        state.candidates.I.as_cute(),
        state.integration.factors.as_cute(),
        state.iteration.Next.as_cute(),
        gpu.current_stream().native_handle,
    )
    prepare = partial(
        kernels.prepare(False),
        state.body.anchor.as_cute(),
        state.body.curve.as_cute(),
        state.body.factor.as_cute(),
        state.body.motion.as_cute(),
        state.candidates.ActiveCount.as_cute(),
        state.candidates.I.as_cute(),
        state.integration.displacement.as_cute(),
        state.integration.factors.as_cute(),
        state.integration.integers.as_cute(),
        state.integration.scalars.as_cute(),
        state.integration.status.as_cute(),
        state.iteration.Caps.as_cute(),
        state.iteration.Next.as_cute(),
        state.iteration.Previous.as_cute(),
        state.plane_data.table.as_cute(),
        state.search_data.Sizes.as_cute(),
        32,
        True,
        state.plane_count,
        bodies,
        gpu.current_stream().native_handle,
    )
    outputs = (
        state.iteration.Previous,
        state.iteration.Next,
        state.iteration.Caps,
        state.integration.factors,
        state.body.factor,
        state.candidates.ActiveCount,
        state.integration.integers,
        state.integration.status,
        state.search_data.Sizes,
    )
    saved = [x.clone() for x in outputs]
    initialize()
    planes()
    publish()
    reference = [x.clone() for x in outputs]
    for x, old in zip(outputs, saved):
        x.copy_(old)
    prepare()
    for x, expected in zip(outputs, reference):
        np.testing.assert_allclose(
            _host_numeric(x), _host_numeric(expected), rtol=0, atol=0
        )
    assert (state.body.factor.numpy(expected=np.float32) > 0).all() and (
        state.body.factor.numpy(expected=np.float32) < 1
    ).all()
    if worlds > 1:
        assert np.unique(state.body.factor.numpy()).size == worlds
    integers[:, Field.rigid_dat_disabled] = 1
    prepare()
    np.testing.assert_array_equal(state.body.factor.numpy(), 1)
    integers[:, 64 : 64 + n] = -1
    integers[:, Field.soft_vertex_count] = n
    state.integration.displacement[:, :, 2] = -0.2
    prepare()
    assert (state.integration.factors.numpy(expected=np.float32) > 0).all()
    assert (state.integration.factors.numpy(expected=np.float32) < 1).all()


def test_dat_prepare():
    for worlds in (1, 8):
        _check_dat_prepare(worlds)


def test_dat_prefix_multiworld_replay():
    # Carry across warp and block boundaries, including a partial last tile.
    for n in (1, 31, 32, 33, 127, 128, 129, 1027, 2047, 2048, 2049, 15953, 32769):
        counts = gpu.zeros((3, n), dtype=gpu.int32)
        offsets = gpu.zeros((3, n + 1), dtype=gpu.int32)
        points = gpu.zeros((3, n))
        launch = gpu.BoundLaunch(
            programs().solver.hybrid_dat.refinement.kernel.prefix,
            counts.as_cute(1),
            offsets.as_cute(1),
            points.as_cute(1),
        )
        graph = gpu.Graph()
        graph.capture(launch)
        rows = np.arange(3 * n, dtype=np.int32).reshape(3, n) % 17
        for values in (rows, np.zeros_like(rows), rows[::-1].copy()):
            counts.copy_(values)
            graph.replay()
            expected = np.zeros((3, n + 1), np.int32)
            expected[:, 1:] = np.cumsum(values, axis=1)
            np.testing.assert_array_equal(offsets.numpy(), expected)


def test_dat_empty_refinement_replay():
    # Reuse one graph across both transitions. Only the second world has
    # a limiting pair on the first active replay. Both have a plane cap.
    worlds, n = 2, 133
    state = DATRefinementAlgo.__new__(DATRefinementAlgo)

    class _SearchWorld(World[gpu.Tensor], lifetime=Lifetime.WORLD):
        pass

    world = _SearchWorld.__new__(_SearchWorld)
    world.contact_grid = 1
    state.search_data = SearchData()
    state.search_data.world = world
    state.jobs, state.refinement_rounds = 1, 7
    state.integration = IntegrationData()
    state.integration.status = gpu.zeros((worlds, 3), dtype=gpu.int32)
    state.integration.status[:, 0] = 1
    state.integration.scalars = gpu.ones((worlds, 1))
    state.integration.factors = gpu.ones((worlds, n))
    integers = gpu.zeros((worlds, 512 + 5), dtype=gpu.int32)
    integers[:, Field.vertex_count] = n
    state.candidates = ContactCandidatesData.allocate(integers, 1)
    state.candidates.I[:, 512:].copy_(
        np.tile(np.array([0, 0, 1, 2, 3], np.int32), (worlds, 1))
    )
    state.candidates.Active.zero_()
    pair = np.array([0.25, 0.25, 0.25, 0, -1, 0, 0, 0], np.float32)
    state.candidates.Coefficients.copy_(np.tile(pair, (worlds, 1, 1)))
    state.iteration = DATIterationData()
    state.iteration.Next = gpu.ones((worlds, n))
    state.iteration.Previous = gpu.zeros((worlds, n))
    state.iteration.Caps = gpu.ones((worlds, n))
    state.allocate_refinement_storage(gpu.empty)
    graph = gpu.Graph()
    graph.capture(state.refine)
    initial = np.ones((worlds, n), np.float32)
    initial[:, -1] = 0.375
    state.iteration.Caps.copy_(initial)
    for counts in ([0, 0], [0, 1], [1, 1], [0, 0]):
        active = np.array(counts, np.int32)
        state.candidates.ActiveCount.copy_(active)
        expected = initial.copy()
        expected[active > 0, 0] = 0.25
        offsets = np.zeros((worlds, n + 1), np.int32)
        offsets[:, 1:] = active[:, None]
        for run in (state.refine, graph.replay):
            state.candidates.I[:, Field.candidate_count] = -1
            state.Offsets.fill_(-1)
            state.iteration.Next.copy_(initial)
            state.iteration.Previous.zero_()
            run()
            np.testing.assert_array_equal(
                state.candidates.I.numpy()[:, Field.candidate_count], 1
            )
            np.testing.assert_array_equal(state.Offsets.numpy(), offsets)
            np.testing.assert_array_equal(state.iteration.Next.numpy(), expected)
            np.testing.assert_array_equal(state.iteration.Previous.numpy(), expected)


def test_dat_gather():
    worlds, owners = 3, 13  # The last tile includes unused subgroups.
    counts_row = np.array(
        [0, 1, 31, 32, 33, 65, 0, 1, 31, 32, 33, 65, 1], dtype=np.int32
    )
    counts = np.tile(counts_row, (worlds, 1))
    offsets = np.tile(
        np.r_[0, np.cumsum(counts_row[:-1])].astype(np.int32), (worlds, 1)
    )
    count_entries = int(counts_row.sum())
    rng = np.random.default_rng(314159)
    bounds = rng.uniform(0.02, 0.98, (worlds, 128, 4)).astype(np.float32)
    entries = rng.integers(0, 128 * 4, (worlds, count_entries), dtype=np.int32)
    dirty = ((np.arange(worlds)[:, None] + np.arange(owners)) % 2).astype(np.int32)
    caps = rng.uniform(0.05, 0.95, (worlds, owners)).astype(np.float32)
    next_initial = rng.uniform(0.1, 0.9, (worlds, owners)).astype(np.float32)
    previous_initial = np.full((worlds, owners), -2, dtype=np.float32)
    expected_next = next_initial.copy()
    for world in range(worlds):
        for owner in range(owners):
            if dirty[world, owner]:
                start = offsets[world, owner]
                ids = entries[world, start : start + counts[world, owner]]
                values = bounds[world].reshape(-1)[ids]
                expected_next[world, owner] = min(
                    caps[world, owner], np.min(values, initial=np.float32(1))
                )
    inputs = (
        bounds,
        counts,
        dirty,
        entries,
        offsets,
        caps,
        next_initial,
        previous_initial,
    )
    kernel = programs().solver.hybrid_dat.refinement.kernel.gather
    results: list[tuple[np.typing.NDArray[np.generic], ...]] = []
    for mode in ("direct", "graph"):
        tensors = [gpu.tensor(array) for array in inputs]

        def launch(tensors: list[gpu.Tensor] = tensors) -> None:
            kernel(
                tensors[0].as_cute(2),
                tensors[1].as_cute(1),
                tensors[2].as_cute(1),
                tensors[3].as_cute(1),
                tensors[4].as_cute(1),
                tensors[5].as_cute(1),
                tensors[6].as_cute(1),
                tensors[7].as_cute(1),
                gpu.current_stream().native_handle,
            )

        if mode == "direct":
            launch()
        else:
            graph = gpu.Graph()
            graph.capture(launch)
            graph.replay()
        gpu.synchronize()
        actual = tuple(tensors[i].numpy() for i in (6, 7, 2))
        for value, expected in zip(
            actual, (expected_next, next_initial, np.zeros_like(dirty))
        ):
            np.testing.assert_array_equal(value, expected, err_msg=mode)
        results.append(actual)
    for direct, graph_result in zip(*results):
        np.testing.assert_array_equal(direct, graph_result)


@pytest.mark.parametrize("analytic", [False, True])
def test_dat_guard_coverage(analytic: bool):
    worlds, n, groups = 4, 273, 259
    blocks, slack = (n + 255) // 256, 0.25
    header = max(v for v in vars(Field).values() if isinstance(v, int)) + 1
    arrays = {
        "body_anchor": np.zeros((worlds, 1, 12), np.float32),
        "body_motion": np.zeros((worlds, 1, 12), np.float32),
        "anchor": np.zeros((worlds, n, 3), np.float32),
        "cache_motion": np.full((worlds, n), 7, np.float32),
        "control": np.tile(np.array([0, 11, 1, 6, 9, 8], np.int32), (worlds, 1)),
        "coverage": np.zeros((worlds, n, 5), np.float32),
        "partial": np.full((worlds, blocks, 2), -1, np.int32),
        "saved": np.zeros((worlds, 14), np.float32),
        "delta": np.zeros((worlds, n, 10), np.float32),
        "point_motion": np.zeros((worlds, n, 4), np.float32),
        "motion": np.full((worlds, n), 8, np.float32),
        "dirty": np.full((worlds, n), 9, np.int32),
        "displacement": np.zeros((worlds, n, 3), np.float32),
        "integers": np.zeros((worlds, header + 2 * n), np.int32),
        "positions": np.zeros((worlds, n, 3), np.float32),
        "scalars": np.zeros((worlds, 8), np.float32),
        "settings": np.zeros((worlds, 14), np.float32),
        "counts": np.full((worlds, groups), 5, np.int32),
        "mask": np.full((worlds, 32), 37, np.int32),
        "history": np.tile(np.array([10, 4, 3, 2], np.int32), (worlds, 1)),
        "status": np.tile(np.array([5, 6, 0], np.int32), (worlds, 1)),
    }
    arrays["positions"][1, [0, 127, 128, 255, 256, 272], 0] = 0.5
    arrays["settings"][2, 13] = 1  # Force due to a setting change, not force flag.
    arrays["integers"][3, Field.collision_vertex_mask] = header
    arrays["integers"][3, header : header + n : 2] = 1
    arrays["positions"][3, :, 1] = 0.5
    arrays["integers"][:, Field.dat_vertex_count] = 9
    order = np.tile(np.arange(n), (worlds, 1))
    if analytic:
        order[3] = np.r_[np.arange(0, n, 2), np.arange(1, n, 2)[::-1]]
        arrays["integers"][:, Field.collision_vertices] = header + n
        arrays["integers"][:, Field.collision_vertex_count] = n
        arrays["integers"][3, Field.collision_vertex_count] = (n + 1) // 2
        arrays["integers"][:, header + n :] = order
    expected = {key: value.copy() for key, value in arrays.items()}
    for w in range(worlds):
        forced = int(not np.array_equal(arrays["settings"][w], arrays["saved"][w]))
        for v in range(n):
            enabled = w != 3 or v % 2 == 0
            changed = int(
                enabled
                and (forced or np.any(np.abs(arrays["positions"][w, v]) > slack))
            )
            expected["dirty"][w, v] = changed
            if enabled:
                expected["motion"][w, v] = 0
                if changed:
                    expected["cache_motion"][w, v] = 0
                    expected["anchor"][w, v] = arrays["positions"][w, v]
        for block in range(blocks):
            expected["partial"][w, block] = [
                expected["dirty"][w, order[w, block * 256 : (block + 1) * 256]].max(
                    initial=0
                ),
                forced,
            ]
        changed = int(expected["partial"][w, :, 0].max())
        expected["control"][w, 0] = changed
        expected["control"][w, 5] = forced
        if forced:
            expected["saved"][w] = arrays["settings"][w]
        if changed:
            expected["control"][w, 4] = 0 if forced else arrays["control"][w, 1]
            expected["control"][w, 1:3] = [0, 1]
            expected["control"][w, 3] += 1
            expected["counts"][w] = 0
            for word in range(32):
                bits = 0
                for lane in range(32):
                    bucket = 32 * word + lane
                    lo, hi = (
                        (bucket * n + 1023) // 1024,
                        ((bucket + 1) * n + 1023) // 1024,
                    )
                    if expected["dirty"][w, lo:hi].any():
                        bits |= 1 << lane
                expected["mask"][w, word] = np.array(bits, np.uint32).view(np.int32)
        expected["status"][w, :2] = 0
        expected["history"][w, 0] += 1
        expected["history"][w, 2:4] = 0
        expected["integers"][w, Field.dat_vertex_count] = 0

    expected["point_motion"][:, :, :3] = arrays["positions"]
    expected["point_motion"][:, :, 3] = expected["motion"]
    kernels = programs().solver.hybrid_dat.coverage.kernel
    outputs = (
        "anchor",
        "cache_motion",
        "control",
        "coverage",
        "partial",
        "saved",
        "delta",
        "motion",
        "point_motion",
        "dirty",
        "integers",
        "counts",
        "mask",
        "history",
        "status",
    )
    for mode in ("direct", "graph"):
        tensors = {name: gpu.tensor(value) for name, value in arrays.items()}

        def calls(tensors: dict[str, gpu.Tensor] = tensors) -> None:
            stream = gpu.current_stream().native_handle
            programs().solver.hybrid_dat.coverage.kernel.dat_guard_tiles(
                analytic, analytic
            )(
                tensors["body_anchor"].as_cute(2),
                tensors["body_motion"].as_cute(2),
                tensors["anchor"].as_cute(2),
                tensors["cache_motion"].as_cute(1),
                tensors["control"].as_cute(1),
                tensors["coverage"].as_cute(2),
                tensors["partial"].as_cute(2),
                tensors["saved"].as_cute(1),
                tensors["delta"].as_cute(2),
                tensors["motion"].as_cute(1),
                tensors["point_motion"].as_cute(2),
                tensors["dirty"].as_cute(1),
                tensors["displacement"].as_cute(2),
                tensors["integers"].as_cute(1),
                tensors["positions"].as_cute(2),
                tensors["scalars"].as_cute(1),
                tensors["settings"].as_cute(1),
                slack,
                0,
                0,
                stream,
            )
            kernels.coverage_publish(
                tensors["counts"].as_cute(1),
                tensors["mask"].as_cute(1),
                tensors["control"].as_cute(1),
                tensors["partial"].as_cute(2),
                tensors["saved"].as_cute(1),
                tensors["dirty"].as_cute(1),
                tensors["history"].as_cute(1),
                tensors["integers"].as_cute(1),
                tensors["settings"].as_cute(1),
                tensors["status"].as_cute(1),
                0,
                1,
                stream,
            )

        if mode == "direct":
            calls()
        else:
            graph = gpu.Graph()
            graph.capture(calls)
            graph.replay()
        gpu.synchronize()
        for name in outputs:
            np.testing.assert_array_equal(
                tensors[name].numpy(), expected[name], err_msg=f"{mode}: {name}"
            )
