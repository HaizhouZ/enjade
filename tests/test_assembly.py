from types import SimpleNamespace

import cuda.bindings.driver as cuda
import numpy as np
from cutlass import cute
from solver_helpers import box

from enjade.aot.dispatch import programs
from enjade.assembly.plan import MaterialPlanAlgo, MaterialTopologyData
from enjade.common import runtime as gpu
from enjade.common.fields import Field
from enjade.model.materials import ShellMaterial
from enjade.model.particles import MPMAlgo, MPMLiquid, MPMSettings
from enjade.model.scene import Model
from enjade.solver.runtime import Simulation, SimulationCfg, SolverSettings


def check_topology():
    rng = np.random.default_rng(71)
    for vertices, triangles, quads in ((5, 1, 0), (8, 2, 2), (129, 61, 71), (401, 129, 127)):
        elements = np.zeros((triangles + quads, 17), np.uint32)
        expected = {}
        for element in range(len(elements)):
            width = 3 if element < triangles else 4
            corners = rng.choice(vertices, width, replace=False)
            elements[element, :width] = corners
            elements[element, 4] = element >= triangles
            for i in range(width):
                for j in range(i, width):
                    a, b = int(corners[i]), int(corners[j])
                    expected.setdefault((min(a, b), max(a, b)), []).append(
                        16 * element + (4 * i + j if a <= b else 4 * j + i)
                    )
        topology = MaterialTopologyData(gpu.tensor(elements), triangles)
        plan = MaterialPlanAlgo(
            SimpleNamespace(plan=topology), SimpleNamespace(model=SimpleNamespace(soft_vertex_count=vertices))
        ).data
        pairs, offsets, sources = plan.pairs.numpy(), plan.contributions.numpy(), plan.sources.numpy()
        actual = {
            tuple(map(int, pair)): sorted(map(int, sources[offsets[i] : offsets[i + 1]]))
            for i, pair in enumerate(pairs)
            if offsets[i] != offsets[i + 1]
        }
        assert actual == {pair: sorted(items) for pair, items in expected.items()}
        rows, columns = plan.rows.numpy(), plan.columns.numpy()
        for vertex in range(vertices):
            neighbors = {b if a == vertex else a for a, b in expected if a == vertex or b == vertex}
            assert set(map(int, columns[rows[vertex] : rows[vertex + 1]])) == neighbors


def check_planes():
    native = programs().assembly.local
    rng = np.random.default_rng(52)
    planes = rng.normal(size=(3, 5, 4)).astype(np.float32)
    settings = rng.uniform(0.1, 2, size=(3, 14)).astype(np.float32)
    previous = rng.normal(size=(3, 5, 3)).astype(np.float32)
    scalars = np.zeros((3, 7), np.float32)
    scalars[:, 6] = [0.01, 0.02, 0.04]
    inputs, options, old, floats = [gpu.tensor(x) for x in (planes, settings, previous, scalars)]
    table, counts = gpu.empty((3, 5, 22)), gpu.full((3,), 99, dtype="int32")
    status = gpu.zeros((3, 4), dtype="int32")
    stream = cuda.CUstream(gpu.current_stream().cuda_stream)
    operands = tuple(
        cute.runtime.from_dlpack(value).mark_layout_dynamic(leading_dim=value.ndim - 1)
        for value in (inputs, options, floats, old, table, counts)
    )

    def prepare():
        native.plane_table(*operands, 6, cuda.CUstream(gpu.current_stream().cuda_stream))

    expected = np.empty((3, 5, 22), np.float32)
    expected[:, :, :3] = planes[:, :, :3]
    expected[:, :, 3] = planes[:, :, 3] + settings[:, 9, None]
    expected[:, :, 4:7] = previous
    expected[:, :, 7] = planes[:, :, 3]
    expected[:, :, 8] = settings[:, 11, None]
    expected[:, :, 9] = settings[:, 12, None] / scalars[:, 6, None]
    expected[:, :, 10:14] = settings[:, None, 4:8]
    expected[:, :, 14] = settings[:, 10, None]
    expected[:, :, 15] = settings[:, 13, None]
    for index, (i, j) in enumerate(((0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2))):
        expected[:, :, 16 + index] = planes[:, :, i] * planes[:, :, j]
    prepare()
    np.testing.assert_allclose(table.numpy(), expected, rtol=1e-6)
    np.testing.assert_array_equal(counts.numpy(), 0)
    graph = gpu.Graph()
    with graph.capture():
        prepare()
    table.zero_()
    graph.replay()
    np.testing.assert_allclose(table.numpy(), expected, rtol=1e-6)
    counts.copy_(np.array([3, 7, 11], np.int32))
    native.plane_count(
        cute.runtime.from_dlpack(status).mark_layout_dynamic(leading_dim=1),
        cute.runtime.from_dlpack(counts).mark_layout_dynamic(leading_dim=0),
        stream,
    )
    np.testing.assert_array_equal(status.numpy()[:, 1], [3, 7, 11])


def check_counts_capacity():
    vertices, capacity = 259, 4
    degrees = np.zeros((1, vertices + 1), np.int32)
    degrees[0, 1:4] = [1, 2, 1]
    offsets = np.zeros((1, vertices + 1), np.int32)
    offsets[0, :3] = [0, 2, 4]
    reserve_values = np.zeros(4 * vertices, np.int32)
    reserve_values[:3] = 2
    integers = gpu.zeros((1, 4), dtype="int32")
    status = gpu.zeros((1, 4), dtype="int32")
    ends = gpu.full((1, vertices), -1, dtype="int32")
    reserve = gpu.tensor(reserve_values)
    arena = gpu.zeros((16,), dtype="int8")
    control = gpu.tensor(np.array([[1, 0, 0, 0]], np.int32))
    ids = gpu.zeros((1, 4, capacity), dtype="int32")
    work = gpu.zeros((1, 8 * capacity), dtype="int32")
    planes = gpu.zeros((1,), dtype="int32")
    cursor = gpu.zeros((1, vertices), dtype="int32")
    vertex_degrees, contact_offsets = gpu.tensor(degrees), gpu.tensor(offsets)
    operands = tuple(
        cute.runtime.from_dlpack(value).mark_layout_dynamic(leading_dim=value.ndim - 1)
        for value in (
            integers,
            status,
            ends,
            reserve,
            arena,
            control,
            ids,
            work,
            planes,
            cursor,
            vertex_degrees,
            contact_offsets,
        )
    )

    def counts():
        programs().assembly.bsr.runtime.counts(*operands, cuda.CUstream(gpu.current_stream().cuda_stream))

    graph = gpu.Graph()
    with graph.capture():
        counts()
    for plane_count in (1, 3):
        for replay in range(4):
            status.copy_(np.array([[0, 2, 0, 0]], np.int32))
            planes.copy_(np.array([plane_count], np.int32))
            ends.fill_(-1)
            contact_offsets.copy_(offsets)
            if replay == 0:
                counts()
            else:
                graph.replay()
            overflow = plane_count == 3
            assert status.numpy()[0, 2] == int(overflow)
            np.testing.assert_array_equal(integers.numpy()[0, 2:4], [0, 2])
            expected = (
                np.full((1, vertices), -1, np.int32) if overflow else offsets[:, :vertices] + degrees[:, 1:]
            )
            np.testing.assert_array_equal(ends.numpy(), expected)
            assert contact_offsets.numpy()[0, vertices] == (0 if overflow else 4)


def check_order_support():
    native = programs().assembly.bsr.runtime.order(False, 4)
    for nodes, contacts in ((125, False), (4129, False), (125, True)):
        words = (nodes + 31) // 32
        width = 70 if nodes == 125 else 145
        neighbors = [{(row + j * 29) % nodes for j in range(1, width + 1)} - {row} for row in range(nodes)]
        material_rows = np.zeros(nodes + 1, np.int32)
        material_rows[1:] = np.cumsum([len(row) for row in neighbors])
        material_columns = np.array([column for row in neighbors for column in sorted(row)], np.int32)
        integers = np.zeros((1, 64), np.int32)
        integers[0, Field.soft_vertex_count] = nodes
        capacity, row = 4, 85
        ids = np.full((1, 4, capacity), -1, np.int32)
        keys = np.zeros((1, 2, capacity), np.int32)
        keys[0, 0] = [10, 30, 20, 40]
        old_offsets = np.zeros((1, 2 * nodes), np.int32)
        ends = np.zeros((1, nodes), np.int32)
        cursor = np.zeros((1, nodes), np.int32)
        sources = np.full((1, 8 * capacity), -1, np.int32)
        births = np.zeros((1, 4 * capacity), np.int32)
        if contacts:
            extra = sorted(set(range(nodes)) - neighbors[row] - {row})[:capacity]
            for slot, other in enumerate(extra):
                ids[0, :2, slot] = [row, other]
                neighbors[row].add(other)
            old_offsets[0, nodes + row] = 2
            ends[0, row] = 4
            cursor[0, row] = 2
            sources[0, :2] = [0, 4]
            births[0, :2] = [8, 12]
        expected_bits = np.zeros((nodes, words), np.uint32)
        for vertex, neighbors_at_vertex in enumerate(neighbors):
            for column in neighbors_at_vertex:
                expected_bits[vertex, column // 32] |= np.uint32(1 << (column % 32))
        expected_degrees = np.array([~len(row) for row in neighbors], np.int32)
        arrays = [
            np.zeros((1, 3), np.int32),
            integers,
            np.array([[1, 0, 0, 0]], np.int32),
            ids,
            np.full((1, 4 * capacity), -1, np.int32),
            keys,
            np.zeros((1, 8 * capacity), np.int32),
            old_offsets,
            ends,
            np.zeros(4 * nodes, np.int32),
            sources,
            cursor,
            np.zeros((1, nodes + 1), np.int32),
            births,
            material_rows,
            material_columns,
            np.zeros((nodes, words), np.uint32),
            np.zeros(nodes, np.int32),
        ]
        tensors = [gpu.tensor(a) for a in arrays]
        operands = [cute.runtime.from_dlpack(t).mark_layout_dynamic(leading_dim=t.ndim - 1) for t in tensors]

        def order():
            native(*operands, cuda.CUstream(gpu.current_stream().cuda_stream))

        graph = gpu.Graph()
        with graph.capture():
            order()
        for replay in range(3):
            for i in (4, 6, 10, 13, 16, 17):
                tensors[i].copy_(arrays[i])
            if replay == 0:
                order()
            else:
                graph.replay()
            np.testing.assert_array_equal(tensors[16].numpy(), expected_bits)
            np.testing.assert_array_equal(tensors[17].numpy(), expected_degrees)
            if contacts:
                np.testing.assert_array_equal(tensors[10].numpy()[0, :4], [0, 8, 4, 12])
                np.testing.assert_array_equal(tensors[4].numpy()[0, [0, 8, 4, 12]], [0, 1, 2, 3])


def test_assembly_preparation_native():
    check_topology()
    check_planes()
    check_counts_capacity()
    check_order_support()


def _check_bulk_diagonal(with_fem):
    cfg = MPMSettings(nodes=8, spacing=0.1, gravity=(0, 0, 0), sweeps=2, boundary=1)
    mpm = MPMAlgo(
        [[0.35, 0.35, 0.35], [0.38, 0.35, 0.35]], [0.001, 0.001], material=MPMLiquid(), settings=cfg
    )
    if with_fem:
        shell = ShellMaterial(young=1000, poisson=0.3, thickness=0.001, density=1000)
        model = shell.create_model(
            [[0.2, 0.2, 0.2], [0.3, 0.2, 0.2], [0.2, 0.3, 0.2]], [[0, 1, 2]], pinned_vertices=[0]
        )
        model.add_mpm(mpm)
    else:
        model = Model.mesh([], mpm=mpm)
    sim = Simulation(model, cfg=SimulationCfg(dt=cfg.dt, gravity=cfg.gravity, sweeps=cfg.sweeps))
    sim.step()
    assembly = sim.solvers[0].assembly
    data = assembly.data
    active = int(assembly.grid.layout.numpy()[1])
    rows, metadata = data.rows.numpy(), data.metadata.numpy()
    coeff, diag = data.coefficients.numpy(), data.bulk_diagonal.numpy()[0]
    expected = []
    for row in range(active):
        matches = [i for i in range(rows[4 * row], rows[4 * row + 1]) if metadata[i, 0] == row]
        assert len(matches) == 1
        ref = int(metadata[matches[0], 1])
        block = coeff[ref >> 2 : (ref >> 2) + 9].reshape(3, 3)
        expected.extend(np.diag(block))
    actual = diag[: 3 * active]
    movable = actual > 0
    np.testing.assert_allclose(actual[movable], np.asarray(expected)[movable], rtol=2e-5, atol=1e-5)
    assert active > 0 and np.all(np.isfinite(actual))
    if with_fem:
        grid = int(assembly.grid.layout.numpy()[0])
        assert active == grid + 3 and np.all(actual[3 * grid : 3 * grid + 3] == 0)
        assert np.all(actual[3 * (grid + 1) : 3 * active] > 0)


def test_bulk_diagonal():
    _check_bulk_diagonal(False)
    _check_bulk_diagonal(True)


def _check_empty_support():
    model = Model.mesh([], bodies=[box()], planes=[(0, 0, 1, 0)])
    sim = Simulation(
        model,
        cfg=SimulationCfg(dt=1 / 120, sweeps=3, solver=SolverSettings(inner=5, residual_forwarding=True)),
    )
    batch = sim.runtime_batches[0]
    offsets = batch.local_data.contact_offsets[0]
    ends = sim.solvers[0].assembly.data.contact_ends[0]
    starts = offsets.numpy()[:-1].copy()
    assert np.any(starts != 0)

    def empty():
        np.testing.assert_array_equal(offsets.numpy()[:-1], starts)
        np.testing.assert_array_equal(ends.numpy(), starts)
        assert offsets.numpy()[-1] == 0

    for captured in (False, True):
        sim.reset()
        # Unused response memory is deliberately invalid. Empty rows must never
        # consume it, regardless of their reserved addresses.
        batch.contact_inputs.fill_(float("nan"))
        if captured:
            run = sim.capture_run()
            run.launch(4)
            status = run.result()
            assert status["error"] == 0 and status["completed"] == 4, status
        else:
            for _ in range(4):
                sim.step()
                empty()
        empty()
        expected = 0.5 - 9.81 / 120**2 * 4 * 5 / 2
        pose = sim.worlds[0].body_pose.numpy()
        np.testing.assert_allclose(pose[0, 2], expected, atol=2e-6)
        assert np.isfinite(pose).all()


def test_empty_support():
    _check_empty_support()
