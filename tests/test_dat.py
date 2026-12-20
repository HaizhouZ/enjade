from functools import partial
from types import SimpleNamespace

import cuda.bindings.driver as cuda
import numpy as np
from cutlass import cute

from enjade.aot.dispatch import programs
from enjade.assembly.data import PlaneStateData
from enjade.common import runtime as gpu
from enjade.common.fields import Field
from enjade.contact.data import ContactCandidatesData, DATIterationData, SearchData
from enjade.contact.runtime_dat import DATRefinementAlgo
from enjade.model.rigid_data import RigidBodyStateData
from enjade.solver.data import IntegrationData


def _check_dat_prepare(worlds):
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
    kernels = programs().contact.dat_refine
    initialize = partial(
        kernels.initialize_dat,
        cute.runtime.from_dlpack(state.candidates.ActiveCount).mark_layout_dynamic(
            leading_dim=state.candidates.ActiveCount.ndim - 1
        ),
        cute.runtime.from_dlpack(state.integration.integers).mark_layout_dynamic(
            leading_dim=state.integration.integers.ndim - 1
        ),
        cute.runtime.from_dlpack(state.integration.status).mark_layout_dynamic(
            leading_dim=state.integration.status.ndim - 1
        ),
        cute.runtime.from_dlpack(state.iteration.Caps).mark_layout_dynamic(
            leading_dim=state.iteration.Caps.ndim - 1
        ),
        cute.runtime.from_dlpack(state.iteration.Next).mark_layout_dynamic(
            leading_dim=state.iteration.Next.ndim - 1
        ),
        cute.runtime.from_dlpack(state.iteration.Previous).mark_layout_dynamic(
            leading_dim=state.iteration.Previous.ndim - 1
        ),
        cute.runtime.from_dlpack(state.search_data.Sizes).mark_layout_dynamic(
            leading_dim=state.search_data.Sizes.ndim - 1
        ),
        cuda.CUstream(gpu.current_stream().cuda_stream),
    )
    planes = partial(
        kernels.planes(False),
        cute.runtime.from_dlpack(state.body.anchor).mark_layout_dynamic(
            leading_dim=state.body.anchor.ndim - 1
        ),
        cute.runtime.from_dlpack(state.body.curve).mark_layout_dynamic(leading_dim=state.body.curve.ndim - 1),
        cute.runtime.from_dlpack(state.body.motion).mark_layout_dynamic(
            leading_dim=state.body.motion.ndim - 1
        ),
        cute.runtime.from_dlpack(state.candidates.I).mark_layout_dynamic(
            leading_dim=state.candidates.I.ndim - 1
        ),
        cute.runtime.from_dlpack(state.integration.displacement).mark_layout_dynamic(
            leading_dim=state.integration.displacement.ndim - 1
        ),
        cute.runtime.from_dlpack(state.integration.factors).mark_layout_dynamic(
            leading_dim=state.integration.factors.ndim - 1
        ),
        cute.runtime.from_dlpack(state.integration.scalars).mark_layout_dynamic(
            leading_dim=state.integration.scalars.ndim - 1
        ),
        cute.runtime.from_dlpack(state.iteration.Caps).mark_layout_dynamic(
            leading_dim=state.iteration.Caps.ndim - 1
        ),
        cute.runtime.from_dlpack(state.iteration.Next).mark_layout_dynamic(
            leading_dim=state.iteration.Next.ndim - 1
        ),
        cute.runtime.from_dlpack(state.plane_data.table).mark_layout_dynamic(
            leading_dim=state.plane_data.table.ndim - 1
        ),
        state.plane_count,
        bodies,
        cuda.CUstream(gpu.current_stream().cuda_stream),
    )
    publish = partial(
        kernels.publish,
        cute.runtime.from_dlpack(state.body.factor).mark_layout_dynamic(
            leading_dim=state.body.factor.ndim - 1
        ),
        cute.runtime.from_dlpack(state.candidates.I).mark_layout_dynamic(
            leading_dim=state.candidates.I.ndim - 1
        ),
        cute.runtime.from_dlpack(state.integration.factors).mark_layout_dynamic(
            leading_dim=state.integration.factors.ndim - 1
        ),
        cute.runtime.from_dlpack(state.iteration.Next).mark_layout_dynamic(
            leading_dim=state.iteration.Next.ndim - 1
        ),
        cuda.CUstream(gpu.current_stream().cuda_stream),
    )
    prepare = partial(
        kernels.prepare(False),
        cute.runtime.from_dlpack(state.body.anchor).mark_layout_dynamic(
            leading_dim=state.body.anchor.ndim - 1
        ),
        cute.runtime.from_dlpack(state.body.curve).mark_layout_dynamic(leading_dim=state.body.curve.ndim - 1),
        cute.runtime.from_dlpack(state.body.factor).mark_layout_dynamic(
            leading_dim=state.body.factor.ndim - 1
        ),
        cute.runtime.from_dlpack(state.body.motion).mark_layout_dynamic(
            leading_dim=state.body.motion.ndim - 1
        ),
        cute.runtime.from_dlpack(state.candidates.ActiveCount).mark_layout_dynamic(
            leading_dim=state.candidates.ActiveCount.ndim - 1
        ),
        cute.runtime.from_dlpack(state.candidates.I).mark_layout_dynamic(
            leading_dim=state.candidates.I.ndim - 1
        ),
        cute.runtime.from_dlpack(state.integration.displacement).mark_layout_dynamic(
            leading_dim=state.integration.displacement.ndim - 1
        ),
        cute.runtime.from_dlpack(state.integration.factors).mark_layout_dynamic(
            leading_dim=state.integration.factors.ndim - 1
        ),
        cute.runtime.from_dlpack(state.integration.integers).mark_layout_dynamic(
            leading_dim=state.integration.integers.ndim - 1
        ),
        cute.runtime.from_dlpack(state.integration.scalars).mark_layout_dynamic(
            leading_dim=state.integration.scalars.ndim - 1
        ),
        cute.runtime.from_dlpack(state.integration.status).mark_layout_dynamic(
            leading_dim=state.integration.status.ndim - 1
        ),
        cute.runtime.from_dlpack(state.iteration.Caps).mark_layout_dynamic(
            leading_dim=state.iteration.Caps.ndim - 1
        ),
        cute.runtime.from_dlpack(state.iteration.Next).mark_layout_dynamic(
            leading_dim=state.iteration.Next.ndim - 1
        ),
        cute.runtime.from_dlpack(state.iteration.Previous).mark_layout_dynamic(
            leading_dim=state.iteration.Previous.ndim - 1
        ),
        cute.runtime.from_dlpack(state.plane_data.table).mark_layout_dynamic(
            leading_dim=state.plane_data.table.ndim - 1
        ),
        cute.runtime.from_dlpack(state.search_data.Sizes).mark_layout_dynamic(
            leading_dim=state.search_data.Sizes.ndim - 1
        ),
        32,
        True,
        state.plane_count,
        bodies,
        cuda.CUstream(gpu.current_stream().cuda_stream),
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
        np.testing.assert_allclose(x.numpy(), expected.numpy(), rtol=0, atol=0)
    assert (state.body.factor.numpy() > 0).all() and (state.body.factor.numpy() < 1).all()
    if worlds > 1:
        assert np.unique(state.body.factor.numpy()).size == worlds
    integers[:, Field.rigid_dat_disabled] = 1
    prepare()
    np.testing.assert_array_equal(state.body.factor.numpy(), 1)
    integers[:, 64 : 64 + n] = -1
    integers[:, Field.soft_vertex_count] = n
    state.integration.displacement[:, :, 2] = -0.2
    prepare()
    assert (state.integration.factors.numpy() > 0).all()
    assert (state.integration.factors.numpy() < 1).all()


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
            programs().contact.dat_refine.prefix,
            counts.as_cute(1), offsets.as_cute(1), points.as_cute(1),
        )
        graph = gpu.Graph()
        with graph.capture():
            launch()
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
    state.search_data = SimpleNamespace(world=SimpleNamespace(contact_grid=1))
    state.jobs, state.refinement_rounds = 1, 7
    state.integration = IntegrationData()
    state.integration.status = gpu.zeros((worlds, 3), dtype=gpu.int32)
    state.integration.status[:, 0] = 1
    state.integration.scalars = gpu.ones((worlds, 1))
    state.integration.factors = gpu.ones((worlds, n))
    integers = gpu.zeros((worlds, 512), dtype=gpu.int32)
    integers[:, Field.vertex_count] = n
    state.candidates = ContactCandidatesData.allocate(worlds, integers, 1)
    state.candidates.I[:, 512:].copy_(np.tile(np.array([0, 0, 1, 2, 3], np.int32), (worlds, 1)))
    state.candidates.Active.zero_()
    pair = np.array([0.25, 0.25, 0.25, 0, -1, 0, 0, 0], np.float32)
    state.candidates.Coefficients.copy_(np.tile(pair, (worlds, 1, 1)))
    state.iteration = DATIterationData()
    state.iteration.Next = gpu.ones((worlds, n))
    state.iteration.Previous = gpu.zeros((worlds, n))
    state.iteration.Caps = gpu.ones((worlds, n))
    state.allocate_refinement_storage(gpu.empty)
    graph = gpu.Graph()
    with graph.capture():
        state._refine()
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
        for run in (state._refine, graph.replay):
            state.candidates.I[:, Field.candidate_count] = -1
            state.Offsets.fill_(-1)
            state.iteration.Next.copy_(initial)
            state.iteration.Previous.zero_()
            run()
            np.testing.assert_array_equal(state.candidates.I.numpy()[:, Field.candidate_count], 1)
            np.testing.assert_array_equal(state.Offsets.numpy(), offsets)
            np.testing.assert_array_equal(state.iteration.Next.numpy(), expected)
            np.testing.assert_array_equal(state.iteration.Previous.numpy(), expected)


def test_dat_gather():
    worlds, owners = 3, 13  # The last tile includes unused subgroups.
    counts_row = np.array([0, 1, 31, 32, 33, 65, 0, 1, 31, 32, 33, 65, 1], dtype=np.int32)
    counts = np.tile(counts_row, (worlds, 1))
    offsets = np.tile(np.r_[0, np.cumsum(counts_row[:-1])].astype(np.int32), (worlds, 1))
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
                expected_next[world, owner] = min(caps[world, owner], np.min(values, initial=np.float32(1)))
    inputs = (bounds, counts, dirty, entries, offsets, caps, next_initial, previous_initial)
    leading = (2, 1, 1, 1, 1, 1, 1, 1)
    kernel = programs().contact.dat_refine.gather
    results = []
    for mode in ("direct", "graph"):
        tensors = [gpu.tensor(array) for array in inputs]

        def launch():
            kernel(
                *(tensor.as_cute(dim) for tensor, dim in zip(tensors, leading)),
                cuda.CUstream(gpu.current_stream().cuda_stream),
            )

        if mode == "direct":
            launch()
        else:
            graph = gpu.Graph()
            with graph.capture():
                launch()
            graph.replay()
        gpu.synchronize()
        actual = tuple(tensors[i].numpy() for i in (6, 7, 2))
        for value, expected in zip(actual, (expected_next, next_initial, np.zeros_like(dirty))):
            np.testing.assert_array_equal(value, expected, err_msg=mode)
        results.append(actual)
    for direct, graph_result in zip(*results):
        np.testing.assert_array_equal(direct, graph_result)


def test_dat_guard_coverage():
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
        "integers": np.zeros((worlds, header + n), np.int32),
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
    expected = {key: value.copy() for key, value in arrays.items()}
    for w in range(worlds):
        forced = int(not np.array_equal(arrays["settings"][w], arrays["saved"][w]))
        for v in range(n):
            enabled = w != 3 or v % 2 == 0
            changed = int(enabled and (forced or np.any(np.abs(arrays["positions"][w, v]) > slack)))
            expected["dirty"][w, v] = changed
            if enabled:
                expected["motion"][w, v] = 0
                if changed:
                    expected["cache_motion"][w, v] = 0
                    expected["anchor"][w, v] = arrays["positions"][w, v]
        for block in range(blocks):
            expected["partial"][w, block] = [
                expected["dirty"][w, block * 256 : (block + 1) * 256].max(initial=0),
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
                    lo, hi = (bucket * n + 1023) // 1024, ((bucket + 1) * n + 1023) // 1024
                    if expected["dirty"][w, lo:hi].any():
                        bits |= 1 << lane
                expected["mask"][w, word] = np.array(bits, np.uint32).view(np.int32)
        expected["status"][w, :2] = 0
        expected["history"][w, 0] += 1
        expected["history"][w, 2:4] = 0
        expected["integers"][w, Field.dat_vertex_count] = 0

    expected["point_motion"][:, :, :3] = arrays["positions"]
    expected["point_motion"][:, :, 3] = expected["motion"]
    guard_names = (
        "body_anchor",
        "body_motion",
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
        "displacement",
        "integers",
        "positions",
        "scalars",
        "settings",
    )
    guard_dims = (2, 2, 2, 1, 1, 2, 2, 1, 2, 1, 2, 1, 2, 1, 2, 1, 1)
    publish_names = (
        "counts",
        "mask",
        "control",
        "partial",
        "saved",
        "dirty",
        "history",
        "integers",
        "settings",
        "status",
    )
    publish_dims = (1, 1, 1, 2, 1, 1, 1, 1, 1, 1)
    kernels = programs().contact.dat_search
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

        def calls():
            stream = cuda.CUstream(gpu.current_stream().cuda_stream)
            kernels.dat_guard_tiles(256, False, False)(
                *(tensors[k].as_cute(d) for k, d in zip(guard_names, guard_dims)), slack, 0, 0, stream
            )
            kernels.coverage_publish(
                *(tensors[k].as_cute(d) for k, d in zip(publish_names, publish_dims)), 0, 1, stream
            )

        if mode == "direct":
            calls()
        else:
            graph = gpu.Graph()
            with graph.capture():
                calls()
            graph.replay()
        gpu.synchronize()
        for name in outputs:
            np.testing.assert_array_equal(tensors[name].numpy(), expected[name], err_msg=f"{mode}: {name}")
