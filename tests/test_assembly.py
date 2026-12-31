from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from itertools import pairwise

import cuda.bindings.driver as cuda
import numpy as np
import pytest
from cutlass import cute
from solver_helpers import box, cloth, grid_masses

import enjade as ej
from enjade import FibericFEM
from enjade.api import _compile
from enjade.api.materials import ShellMaterial
from enjade.api.simulation import Simulation, SimulationCfg, SolverSettings
from enjade.backend import runtime as gpu
from enjade.backend.aot.dispatch import programs
from enjade.core.fields.spec import Field
from enjade.core.layout.plan import MaterialPlanAlgo, MaterialTopologyData
from enjade.domains.mpm.particles import MPMAlgo, MPMClay, MPMSettings
from enjade.execution.scheduler.outer import control


@dataclass(frozen=True)
class _MaterialGeometry:
    soft_vertex_count: int
    mpm: None = None


@dataclass(frozen=True)
class _MaterialWorld:
    model: _MaterialGeometry
    material_revision: int = 0
    input_key: int | None = None


def check_topology():
    rng = np.random.default_rng(71)
    for vertices, triangles, quads in (
        (5, 1, 0),
        (8, 2, 2),
        (129, 61, 71),
        (401, 129, 127),
    ):
        elements = np.zeros((triangles + quads, 17), np.uint32)
        expected: dict[tuple[int, int], list[int]] = {}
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
            topology,
            _MaterialWorld(_MaterialGeometry(vertices)),
        ).data
        pairs, offsets, sources = (
            plan.pairs.numpy(expected=np.int32),
            plan.contributions.numpy(expected=np.int32),
            plan.sources.numpy(expected=np.int32),
        )
        actual = {
            tuple(map(int, pair)): sorted(
                map(int, sources[offsets[i] : offsets[i + 1]])
            )
            for i, pair in enumerate(pairs)
            if offsets[i] != offsets[i + 1]
        }
        assert actual == {pair: sorted(items) for pair, items in expected.items()}
        rows, columns = (
            plan.rows.numpy(expected=np.int32),
            plan.columns.numpy(expected=np.int32),
        )
        for vertex in range(vertices):
            neighbors = {
                b if a == vertex else a
                for a, b in expected
                if a == vertex or b == vertex
            }
            assert set(map(int, columns[rows[vertex] : rows[vertex + 1]])) == neighbors


def check_planes():
    native = programs().solver.assembly.local_init.kernel
    rng = np.random.default_rng(52)
    planes = rng.normal(size=(3, 5, 4)).astype(np.float32)
    settings = rng.uniform(0.1, 2, size=(3, 14)).astype(np.float32)
    previous = rng.normal(size=(3, 5, 3)).astype(np.float32)
    scalars = np.zeros((3, 7), np.float32)
    scalars[:, 6] = [0.01, 0.02, 0.04]
    inputs, options, old, floats = [
        gpu.tensor(x) for x in (planes, settings, previous, scalars)
    ]
    table, counts = gpu.empty((3, 5, 22)), gpu.full((3,), 99, dtype="int32")
    status = gpu.zeros((3, 4), dtype="int32")
    stream = cuda.CUstream(gpu.current_stream().cuda_stream)
    operands = tuple(
        value.as_cute() for value in (inputs, options, floats, old, table, counts)
    )

    def prepare():
        native.assembly_local_plane_table(
            operands[0],
            operands[1],
            operands[2],
            operands[3],
            operands[4],
            operands[5],
            6,
            0,
            cuda.CUstream(gpu.current_stream().cuda_stream),
        )

    expected = np.empty((3, 5, 22), np.float32)
    expected[:, :, :3] = planes[:, :, :3]
    expected[:, :, 3] = planes[:, :, 3] + settings[:, 9, None]
    expected[:, :, 4:7] = previous
    expected[:, :, 7] = planes[:, :, 3]
    expected[:, :, 8] = settings[:, 11, None]
    expected[:, :, 9] = settings[:, 12, None] / scalars[:, 6, None]
    expected[:, :, 10:14] = settings[:, None, 4:8]
    expected[:, :, 11:14:2] = 0
    expected[:, :, 14] = settings[:, 10, None]
    expected[:, :, 15] = settings[:, 13, None]
    for index, (i, j) in enumerate(((0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2))):
        expected[:, :, 16 + index] = planes[:, :, i] * planes[:, :, j]
    prepare()
    np.testing.assert_allclose(table.numpy(expected=np.float32), expected, rtol=1e-6)
    np.testing.assert_array_equal(counts.numpy(), 0)
    graph = gpu.Graph()
    graph.capture(prepare)
    table.zero_()
    graph.replay()
    np.testing.assert_allclose(table.numpy(expected=np.float32), expected, rtol=1e-6)
    counts.copy_(np.array([3, 7, 11], np.int32))
    native.assembly_local_plane_count(
        status.as_cute(1),
        counts.as_cute(0),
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
        value.as_cute()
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
        programs().solver.assembly.bsr.numeric.kernel.counts(
            operands[0],
            operands[1],
            operands[2],
            operands[3],
            operands[4],
            operands[5],
            operands[6],
            operands[7],
            operands[8],
            operands[9],
            operands[10],
            operands[11],
            cuda.CUstream(gpu.current_stream().cuda_stream),
        )

    graph = gpu.Graph()
    graph.capture(counts)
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
                np.full((1, vertices), -1, np.int32)
                if overflow
                else offsets[:, :vertices] + degrees[:, 1:]
            )
            np.testing.assert_array_equal(ends.numpy(), expected)
            assert contact_offsets.numpy()[0, vertices] == (0 if overflow else 4)


def check_order_support():
    native = programs().solver.assembly.bsr.numeric.kernel.order(False, 4)
    for nodes, contacts in ((125, False), (4129, False), (125, True)):
        words = (nodes + 31) // 32
        width = 70 if nodes == 125 else 145
        neighbors = [
            {(row + j * 29) % nodes for j in range(1, width + 1)} - {row}
            for row in range(nodes)
        ]
        material_rows = np.zeros(nodes + 1, np.int32)
        material_rows[1:] = np.cumsum([len(row) for row in neighbors])
        material_columns = np.array(
            [column for row in neighbors for column in sorted(row)], np.int32
        )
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
            np.column_stack((material_rows[:-1], material_rows[1:])),
            material_columns,
            np.zeros((nodes, words), np.uint32),
            np.zeros(nodes, np.int32),
        ]
        tensors = [gpu.tensor(a) for a in arrays]
        operands = [t.as_cute() for t in tensors]

        def order(operands: list[cute.Tensor] = operands) -> None:
            native(
                operands[0],
                operands[1],
                operands[2],
                operands[3],
                operands[4],
                operands[5],
                operands[6],
                operands[7],
                operands[8],
                operands[9],
                operands[10],
                operands[11],
                operands[12],
                operands[13],
                operands[14],
                operands[15],
                operands[16],
                operands[17],
                cuda.CUstream(gpu.current_stream().cuda_stream),
            )

        graph = gpu.Graph()
        graph.capture(order)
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
                np.testing.assert_array_equal(
                    tensors[4].numpy()[0, [0, 8, 4, 12]], [0, 1, 2, 3]
                )


def test_assembly_preparation_native():
    check_topology()
    check_planes()
    check_counts_capacity()
    check_order_support()


def test_material_pair_addresses():
    # Cross warp and block boundaries with an incomplete final vertex group.
    sim = Simulation(cloth(13, pinned=True, ground=False), cfg=SimulationCfg(sweeps=3))
    sim.step()
    assembly = sim.execution.solvers[0].assembly
    data = assembly.data
    pairs = assembly.material.pairs.numpy(expected=np.int32)
    tiles = assembly.material.tiles.numpy(expected=np.int32)
    task, vertex = np.take(tiles, 0, axis=0), np.take(tiles, 1, axis=0)
    assert len(task) % 32 == 0
    np.testing.assert_array_equal(np.sort(task[task >= 0]), np.arange(len(pairs)))
    diagonal = np.take(pairs, task[vertex >= 0], axis=0)
    np.testing.assert_array_equal(np.sort(diagonal[:, 0]), np.arange(data.soft))
    np.testing.assert_array_equal(diagonal[:, 0], diagonal[:, 1])
    np.testing.assert_array_equal(diagonal[:, 0], vertex[vertex >= 0])
    assert np.all(vertex[task < 0] == -1)

    # Both directions must address the same nine coefficients. Only the
    # lower-triangle reference carries the transpose flag.
    rows = data.rows.numpy(expected=np.int32)
    metadata = data.metadata[: int(rows[1 : 4 * data.soft : 4].max())].numpy()
    for k in task[(task >= 0) & (vertex < 0)]:
        i, j = int(pairs[k, 0]), int(pairs[k, 1])
        assert i < j
        for row, col, transpose in ((i, j, 0), (j, i, 1)):
            begin, end = rows[4 * row : 4 * row + 2]
            entries = metadata[begin:end]
            refs = entries[entries[:, 0] == col, 1]
            np.testing.assert_array_equal(refs, [(9 * k << 2) | transpose])


def _check_bulk_diagonal(with_fem: bool):
    cfg = MPMSettings(nodes=8, spacing=0.1, gravity=(0, 0, 0), sweeps=2, boundary=1)
    mpm = MPMAlgo(
        [[0.35, 0.35, 0.35], [0.38, 0.35, 0.35]],
        [0.001, 0.001],
        material=MPMClay(density=1000),
        settings=cfg,
    )
    if with_fem:
        shell = ShellMaterial(young=1000, poisson=0.3, thickness=0.001, density=1000)
        model = _compile.shell(
            shell,
            [[0.2, 0.2, 0.2], [0.3, 0.2, 0.2], [0.2, 0.3, 0.2]],
            [[0, 1, 2]],
            pinned_vertices=[0],
        )
        _compile.attach_mpm(model, mpm)
    else:
        model = _compile.mesh([], mpm=mpm)
    sim = Simulation(
        model, cfg=SimulationCfg(dt=cfg.dt, gravity=cfg.gravity, sweeps=cfg.sweeps)
    )
    sim.step()
    from enjade.solver.assembly.mpm_step import MPMAssemblyAlgo

    assembly = sim.execution.solvers[0].assembly
    if not isinstance(assembly, MPMAssemblyAlgo):
        raise TypeError("Expected MPM assembly")
    data = assembly.data
    active = int(assembly.grid.layout.numpy()[1])
    rows, metadata = (
        data.rows.numpy(expected=np.int32),
        data.metadata.numpy(expected=np.int32),
    )
    coeff, diag = (
        data.coefficients.numpy(expected=np.float32),
        data.bulk_diagonal.numpy(expected=np.float32)[0],
    )
    # At rest each incident cell contributes V*(3*mu + K)/(16*h^2)
    # per axis and deposits rho*V/8 of mass. Grid tangents are matrix-free.
    grid = int(assembly.grid.layout.numpy()[0])
    mass = grid_masses(sim)
    mu, lam = mpm.parameters.numpy(expected=np.float32)[:2]
    expected = np.repeat(
        mass
        * (cfg.dt**-2 + (4 * mu + lam) / (2 * cfg.spacing**2 * mpm.material.density)),
        3,
    ).tolist()
    np.testing.assert_allclose(diag[: 3 * grid], expected, rtol=2e-5, atol=1e-5)
    for row in range(grid, active):
        matches = [
            i for i in range(rows[4 * row], rows[4 * row + 1]) if metadata[i, 0] == row
        ]
        assert len(matches) == 1
        ref = int(metadata[matches[0], 1])
        block = coeff[ref >> 2 : (ref >> 2) + 9].reshape(3, 3)
        expected.extend(np.diag(block))
    actual = diag[: 3 * active]
    movable = actual > 0
    np.testing.assert_allclose(
        actual[movable], np.asarray(expected)[movable], rtol=2e-5, atol=1e-5
    )
    assert active > 0 and np.all(np.isfinite(actual))
    if with_fem:
        assert active == grid + 3 and np.all(actual[3 * grid : 3 * grid + 3] == 0)
        assert np.all(actual[3 * (grid + 1) : 3 * active] > 0)


def test_bulk_diagonal():
    _check_bulk_diagonal(False)
    _check_bulk_diagonal(True)


def _check_empty_support():
    model = ej.SceneCfg(obstacles=(box(),), planes={"ground": ej.PlaneCfg()}).to_model()
    sim = Simulation(
        model,
        cfg=SimulationCfg(
            dt=1 / 120,
            sweeps=3,
            solver=SolverSettings(inner=5, residual_forwarding=True),
        ),
    )
    batch = sim.runtime_batches[0]
    offsets = batch.local_data.contact_offsets[0]
    ends = sim.execution.solvers[0].assembly.data.contact_ends[0]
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
        pose = sim.worlds[0].body_pose.numpy(expected=np.float32)
        np.testing.assert_allclose(pose[0, 2], expected, atol=2e-6)
        assert np.isfinite(pose).all()


def test_empty_support():
    _check_empty_support()


def test_masked_columns_ignore_retired_tiles():
    # The middle tile is stale. The last tile contains only a partial word.
    n = 2051
    words = (n + 31) // 32
    bits = np.zeros((n, words + 1), np.uint32)
    bits[0, [0, 32, 64, words]] = [2, 1, 4, 0b101]
    bits[1, 0] = 1  # Empty mask after the last neighbor left this row.
    rows = np.zeros(4 * n + 1, np.int32)
    rows[3] = rows[7] = 1
    rows[4] = rows[5] = rows[1] = 2
    layout = np.zeros((1, 64), np.int32)
    layout[0, Field.soft_vertex_count] = n
    metadata = gpu.tensor(np.full((8, 2), -1, np.int32))
    tensors = (
        gpu.tensor(rows),
        metadata,
        gpu.tensor(bits),
        gpu.zeros((1, 3), dtype=gpu.int32),
        gpu.zeros((1, 4), dtype=gpu.int32),
        gpu.tensor(layout),
        gpu.zeros((1, 2), dtype=gpu.int32),
        gpu.zeros(n + 1, dtype=gpu.int32),
    )
    launch = gpu.BoundLaunch(
        programs().solver.assembly.bsr.columns.kernel.assembly_bsr_runtime_columns,
        *(v.as_cute() for v in tensors),
        2,
        0,
    )
    launch()
    np.testing.assert_array_equal(
        metadata.numpy()[:, 0], [1, 2050, -1, -1, -1, -1, -1, -1]
    )


def test_contact_key_merge_with_retired_entries():
    native = programs().solver.assembly.bsr.numeric.kernel.order(True, 2)
    rng = np.random.default_rng(21)
    # Rows can be overwritten in place while a contact is retired or born.
    for old, fresh in [(0, 1), (12, 0), (16, 16), (31, 2), (34, 40)]:
        cap = old + fresh
        slots = rng.permutation(cap).astype(np.int32)
        keys = np.stack([slots // 5, slots % 5])[None]
        codes = (4 * np.arange(cap) + np.arange(cap) % 4).astype(np.int32)
        retained = codes[:old][np.argsort(slots[:old])]
        retained[::4] = -1
        expected = np.r_[retained[retained >= 0], codes[old:]]
        expected = expected[np.argsort(slots[expected // 4])]
        sources = np.full((1, 8 * cap), -1, np.int32)
        sources[0, :old] = retained
        births = np.zeros((1, 4 * cap), np.int32)
        births[0, :fresh] = codes[old:]
        data = [
            np.zeros((1, 3), np.int32),
            np.zeros((1, 64), np.int32),
            np.array([[2, 0, 0, 1]], np.int32),
            np.zeros((1, 4, cap), np.int32),
            np.full((1, 4 * cap), -1, np.int32),
            keys,
            np.zeros((1, 8 * cap), np.int32),
            np.array([[0, old]], np.int32),
            np.array([[len(expected)]], np.int32),
            np.zeros(4, np.int32),
            sources,
            np.array([[fresh]], np.int32),
            np.zeros((1, 2), np.int32),
            births,
        ]
        tensors = [gpu.tensor(a) for a in data]
        args = [x.as_cute() for x in tensors]
        native(
            args[0],
            args[1],
            args[2],
            args[3],
            args[4],
            args[5],
            args[6],
            args[7],
            args[8],
            args[9],
            args[10],
            args[11],
            args[12],
            args[13],
            None,
            None,
            None,
            None,
            cuda.CUstream(gpu.current_stream().cuda_stream),
        )
        np.testing.assert_array_equal(tensors[10].numpy()[0, : len(expected)], expected)
        np.testing.assert_array_equal(
            tensors[4].numpy()[0, expected], np.arange(len(expected))
        )


def test_independent_contact_row_sorts():
    # Four different merge depths in one block and an incomplete final block.
    counts = np.array([1, 33, 0, 71, 65, 4, 7], np.int32)
    n = len(counts)
    cap = int(counts.sum())
    starts = np.r_[np.int32(0), np.cumsum(counts[:-1], dtype=np.int32)]
    ends = starts + counts
    keys = np.random.default_rng(24).permutation(cap).astype(np.int32)
    codes = 4 * np.arange(cap, dtype=np.int32)
    reserve = np.zeros(4 * n, np.int32)
    reserve[3 * n :] = starts
    births = np.zeros((1, 4 * cap), np.int32)
    births[0, :cap] = codes
    data = [
        np.zeros((1, 3), np.int32),
        np.zeros((1, 64), np.int32),
        np.array([[1, 0, 0, 1]], np.int32),
        np.zeros((1, 4, cap), np.int32),
        np.full((1, 4 * cap), -1, np.int32),
        np.stack([keys // 5, keys % 5])[None],
        np.zeros((1, 8 * cap), np.int32),
        np.zeros((1, 2 * n), np.int32),
        ends[None],
        reserve,
        np.full((1, 8 * cap), -1, np.int32),
        counts[None],
        np.r_[starts, np.int32(cap)][None],
        births,
    ]
    tensors = [gpu.tensor(a) for a in data]
    args = [x.as_cute() for x in tensors]
    native = programs().solver.assembly.bsr.numeric.kernel.order(True, 2)
    native(
        args[0],
        args[1],
        args[2],
        args[3],
        args[4],
        args[5],
        args[6],
        args[7],
        args[8],
        args[9],
        args[10],
        args[11],
        args[12],
        args[13],
        None,
        None,
        None,
        None,
        cuda.CUstream(gpu.current_stream().cuda_stream),
    )
    expected = np.concatenate(
        [codes[a:b][np.argsort(keys[a:b])] for a, b in zip(starts, ends)]
    )
    np.testing.assert_array_equal(tensors[10].numpy()[0, :cap], expected)
    np.testing.assert_array_equal(tensors[4].numpy()[0, expected], np.arange(cap))


def test_contact_reference_compaction_across_warp_boundary():
    sizes = np.array([0, 1, 2, 7, 16, 31, 32, 33, 50, 65], dtype=np.int32)
    n = len(sizes)
    offsets = np.r_[0, sizes.cumsum()].astype(np.int32)
    m = int(offsets[-1])
    rng = np.random.default_rng(83)
    # The row is already in contact-key order. Numeric selection must retain
    # that order, including the partial last warp and rows that become empty.
    codes = rng.permutation(m).astype(np.int32)
    masks = rng.integers(0, 16, size=(m + 3) // 4, dtype=np.int32)
    layout = np.zeros((1, 64), np.int32)
    layout[0, Field.soft_vertex_count] = n
    reserve = np.zeros(4 * n, np.int32)
    reserve[3 * n :] = offsets[:-1]
    births = gpu.full((1, m), -1, dtype=gpu.int32)
    counts = gpu.zeros((1, n + 1), dtype=gpu.int32)
    selection = gpu.tensor(masks[None, :])
    tensors = (
        gpu.tensor(offsets[None, 1:]),
        gpu.zeros((1, 2), dtype=gpu.int32),
        gpu.zeros(1),
        gpu.zeros((1, 4), dtype=gpu.int32),
        counts,
        gpu.tensor(codes[None, :]),
        selection,
        gpu.tensor(reserve),
        gpu.zeros(4 * n + 1, dtype=gpu.int32),
        gpu.zeros((1, 3), dtype=gpu.int32),
        gpu.tensor(layout),
        gpu.zeros((1, n), dtype=gpu.int32),
        births,
        gpu.tensor(offsets[None, :]),
    )
    launch = gpu.BoundLaunch(
        programs().solver.assembly.bsr.columns.kernel.assembly_bsr_runtime_references,
        *(v.as_cute() for v in tensors),
    )
    graph = gpu.Graph()
    graph.capture(launch)
    for selected in (masks, np.zeros_like(masks), np.full_like(masks, 15)):
        selection.copy_(selected[None, :])
        graph.replay()
        actual, lengths = births.numpy()[0], counts.numpy()[0, 1:]
        for i, (start, stop) in enumerate(pairwise(offsets)):
            row = codes[start:stop]
            expected = row[(selected[row // 4] & (1 << (row % 4))) != 0]
            assert lengths[i] == len(expected)
            np.testing.assert_array_equal(actual[start : start + lengths[i]], expected)


def test_full_capacity_sparse_arena_keeps_live_rows_together():
    model = cloth(32, ground=False)
    model.contact.capacity = 65536
    sim = Simulation(model, cfg=SimulationCfg(sweeps=3))
    data = sim.execution.solvers[0].assembly.data
    assert data.capacity == data.row_pool == 1024 * 1024
    sim.enable_graph()
    for _ in range(2):
        sim.step()
        rows = data.rows.numpy(expected=np.int32)
        table = rows[:-1].reshape(-1, 4)
        starts, ends, sizes = table[:, 0], table[:, 1], table[:, 2]
        assert np.all(starts < ends)
        assert np.all(ends <= starts + sizes)
        assert np.max(starts + sizes) <= rows[-1] < data.capacity // 4
        assert not data.diagnostic.numpy().any()


@pytest.mark.parametrize("mode", ["eager", "flat", "while"])
def test_sparse_prefix_replay(mode: str, pytestconfig: pytest.Config):
    # Recreate the capture to exercise allocator reuse in the extended suite.
    for _ in range(128 if pytestconfig.getoption("--long") else 1):
        check_prefix_replay(mode)


def check_prefix_replay(mode: str):
    sweeps = 9
    rows = np.zeros(17, np.int32)
    rows[:16:4] = np.arange(4) * 4
    rows[2:16:4] = 4
    rows[-1] = 16
    settings = np.zeros((1, 64), np.int32)
    settings[0, Field.soft_vertex_count] = 4
    data = [
        rows,
        np.full(4, 4, np.int32),
        np.full(5, -1, np.int32),
        np.array([0, 4], np.int32),
        np.zeros(5, np.int32),
        np.zeros((1, 3), np.int32),
        np.zeros((1, 3), np.int32),
        settings,
        np.array([[1, 0, 0, 0]], np.int32),
    ]
    tensors = [gpu.tensor(a) for a in data]
    launch = gpu.BoundLaunch(
        programs().solver.assembly.bsr.numeric.kernel.prefix(2),
        *(v.as_cute() for v in tensors),
        16,
    )
    counter: gpu.Tensor | None = None
    branch: gpu.Stream | None = None
    if mode == "while":
        counter = gpu.empty(1, dtype=gpu.int32)
        branch = gpu.conditional_stream()
    graph = gpu.Graph() if mode != "eager" else None

    def run():
        for _ in range(sweeps):
            launch()

    if graph is not None:

        def record_commands():
            if mode == "while":
                if counter is None:
                    raise ValueError("Expected loop counter")
                start = partial(control, counter, sweeps)
                with gpu.conditional(
                    gpu.ConditionalMode.WHILE, branch, start
                ) as repeat:
                    launch()
                    control(counter, 0, repeat)
            else:
                run()

        graph.capture(record_commands)
    for _ in range(8):
        tensors[2].fill_(-1)
        if graph is None:
            run()
        else:
            graph.replay()
        np.testing.assert_array_equal(tensors[2].numpy(), [0, -1, -1, -1, -1])
    data[0][1:16:4] = np.arange(1, 5) * 4
    data[0][3:16:4] = 1
    data[2][0] = 0
    for expected, device in zip(data, tensors, strict=True):
        np.testing.assert_array_equal(device.numpy(), expected)
    if mode == "while":
        if counter is None:
            raise ValueError("Expected loop counter")
        assert counter.numpy().item() == 0


def test_sparse_row_growth_and_partition():
    # Skew the first 300 rows across multiple scan strips.
    n, blocks = 18000, 288
    degrees = np.full(n, 8, np.int32)
    degrees[:300] = 96
    original = np.arange(blocks + 1, dtype=np.int32) * n // blocks
    layout = np.zeros((1, 64), np.int32)
    layout[0, Field.soft_vertex_count] = n
    rows = gpu.zeros((4 * n + 1,), dtype="int32")
    counts = gpu.tensor(~degrees)
    bounds = gpu.tensor(3 * original)
    diag = gpu.zeros((1, 3), dtype="int32")
    pool = 1 << 20
    tensors = (
        rows,
        counts,
        gpu.zeros((n + 1,), dtype="int32"),
        bounds,
        gpu.zeros((n + 1,), dtype="int32"),
        diag,
        gpu.zeros((1, 3), dtype="int32"),
        gpu.tensor(layout),
        gpu.tensor(np.array([[2, 0, 0, 1]], np.int32)),
    )
    args = [t.as_cute() for t in tensors]
    launch = gpu.BoundLaunch(
        programs().solver.assembly.bsr.numeric.kernel.prefix(2), *args, pool
    )

    def check():
        launch()
        assert not diag.numpy().any()
        table = rows.numpy(expected=np.int32)[:-1].reshape(n, 4)
        np.testing.assert_array_equal(table[:, 1] - table[:, 0], degrees)
        assert np.all(table[:, 2] >= degrees)
        order = np.argsort(table[:, 0])
        ends = table[order, 0] + table[order, 2]
        assert np.all(ends[:-1] <= table[order[1:], 0])
        assert ends[-1] <= pool
        offsets = bounds.numpy(expected=np.int32)
        assert offsets[0] == 0 and offsets[-1] == 3 * n
        assert np.all(offsets % 3 == 0)
        assert np.all((np.diff(offsets) >= 0) & (np.diff(offsets) <= 288))
        return table

    first = check()
    prefix = np.r_[0, np.cumsum(degrees + 1)]
    expected = [0]
    for i in range(1, blocks):
        raw = np.searchsorted(prefix, prefix[-1] * i // blocks)
        expected.append(
            int(max(expected[-1], n - 96 * (blocks - i), min(raw, expected[-1] + 96)))
        )
    expected.append(n)
    np.testing.assert_array_equal(
        bounds.numpy(expected=np.int32), 3 * np.asarray(expected)
    )
    # Grow an isolated row without moving the others.
    degrees[301] = 48
    counts.copy_(~degrees)
    second = check()
    np.testing.assert_array_equal(first[302:, 0], second[302:, 0])
    # The requested slack no longer fits, but the exact pattern does.
    degrees[:] = 40
    counts.copy_(~degrees)
    check()
    degrees[:] = 70
    counts.copy_(~degrees)
    launch()
    assert diag.numpy()[0, 0] != 0


def test_material_tiles_irregular_rows():
    # Use actual assembly inputs. A fan produces a long first row, shared
    # diagonals and short boundary rows. Leave one vertex isolated.
    for size in (0, 1, 8, 9, 17, 33, 64, 128, 129):
        n = size + int(size > 1)
        cells = np.zeros((max(0, size - 2), 17), np.uint32)
        cells[:, 1] = np.arange(len(cells)) + 1
        cells[:, 2] = np.arange(len(cells)) + 2
        topology = MaterialTopologyData(gpu.tensor(cells), len(cells))
        world = _MaterialWorld(_MaterialGeometry(n))
        plan = MaterialPlanAlgo(topology, world).data
        pairs = plan.pairs.numpy(expected=np.int32)
        sizes = np.bincount(pairs[:, 0], minlength=n)
        np.testing.assert_array_equal(
            plan.pair_rows.numpy(expected=np.int32),
            np.concatenate((np.zeros(1, dtype=sizes.dtype), sizes)).cumsum(),
        )
        tasks, vertices = plan.tiles.numpy(expected=np.int32)
        assert len(tasks) % 32 == 0
        np.testing.assert_array_equal(np.sort(tasks[tasks >= 0]), np.arange(len(pairs)))
        np.testing.assert_array_equal(
            np.sort(vertices[vertices >= 0]), np.arange(len(sizes))
        )
        for segment in tasks.reshape(-1, 8, 4).transpose(0, 2, 1).reshape(-1, 8):
            valid = segment[segment >= 0]
            assert len(set(pairs[valid, 0])) <= 1
            assert np.all(np.diff(valid) == 1)


def test_contact_count_strips():
    # Include full tiles, multiple partial strips and zero-length ranges.
    native = programs().solver.assembly.bsr.numeric.kernel
    for n in (31, 129, 1023, 1024, 1025, 4095, 4096, 4097, 15953):
        cap = n
        degrees = gpu.zeros((1, n + 1), dtype=gpu.int32)
        offsets = gpu.tensor((np.arange(n + 1, dtype=np.int32) * 4)[None, :])
        ends = gpu.zeros((1, n), dtype=gpu.int32)
        reserve = gpu.zeros(4 * n, dtype=gpu.int32)
        reserve[:n].fill_(4)
        status = gpu.zeros((1, 4), dtype=gpu.int32)
        tensors = (
            gpu.zeros((1, 4), dtype=gpu.int32),
            status,
            ends,
            reserve,
            gpu.zeros(16, dtype=gpu.int8),
            gpu.tensor(np.array([[2, 0, 0, 1]], np.int32)),
            gpu.zeros((1, 4, cap), dtype=gpu.int32),
            gpu.zeros((1, 8 * cap), dtype=gpu.int32),
            gpu.zeros(1, dtype=gpu.int32),
            gpu.zeros((1, n), dtype=gpu.int32),
            degrees,
            offsets,
        )
        launch = gpu.BoundLaunch(native.counts, *(v.as_cute() for v in tensors))
        graph = gpu.Graph()
        graph.capture(launch)
        for shift in (0, 2):
            counts = (np.arange(n, dtype=np.int32) + shift) % 5
            degrees.copy_(np.r_[np.int32(0), counts][None, :])
            graph.replay()
            assert status.numpy()[0, 2] == 0
            np.testing.assert_array_equal(ends.numpy()[0], 4 * np.arange(n) + counts)
            np.testing.assert_array_equal(
                reserve.numpy()[3 * n :], np.r_[0, np.cumsum(counts[:-1])]
            )
            assert offsets.numpy()[0, n] == counts.sum()


def test_publish_long_prescribed_rows():
    # Two tails in one CTA and a third in the partial final CTA.
    n = 531
    pinned = np.zeros(n, bool)
    pinned[[2, 5, n - 1]] = True
    layout = np.zeros((1, 64 + n), np.int32)
    layout[0, Field.soft_vertex_count] = n
    layout[0, Field.particle_flags] = 64
    layout[0, Field.particle_mass] = 0
    layout[0, 64:] = ~pinned
    adj: list[list[tuple[int, int]]] = [[] for _ in range(n)]
    expected: list[float] = []
    for i in range(n):
        for j in range(i + 1, n):
            if not (pinned[i] or pinned[j] or j == i + 1):
                continue
            packed = (i + j) % 2
            ref = (len(expected) << 2) | (packed << 1)
            adj[i].append((j, ref))
            adj[j].append((i, ref | 1))
            expected.extend(
                [0.0 if pinned[i] or pinned[j] else 1.0] * (6 if packed else 9)
            )
    offsets = np.r_[0, np.cumsum(list(map(len, adj)))]
    rows = np.zeros(4 * n + 1, np.int32)
    rows[0:-1:4], rows[1::4] = offsets[:-1], offsets[1:]
    metadata = np.array([entry for row in adj for entry in row], np.int32)
    for width in (6, 12):
        inverse = gpu.ones((3 * n, width))
        residual = gpu.zeros((n, 3, 1))
        diag = gpu.zeros((1, 3), dtype=gpu.int32)
        coefficients = gpu.ones(len(expected))
        tensors = (
            inverse,
            diag,
            residual,
            gpu.ones(3 * n),
            gpu.tensor(layout),
            gpu.ones((1, n)),
            gpu.tensor(rows),
            gpu.tensor(metadata),
            coefficients,
        )
        launch = gpu.BoundLaunch(
            programs().solver.assembly.bsr.numeric.kernel.publish,
            *(v.as_cute() for v in tensors),
        )
        launch()
        assert not diag.numpy().any()
        np.testing.assert_array_equal(coefficients.numpy(), expected)
        np.testing.assert_array_equal(
            residual.numpy().reshape(-1), np.repeat(~pinned, 3)
        )
        np.testing.assert_array_equal(
            inverse.numpy().reshape(-1), np.repeat(~pinned, 3 * width)
        )
        # Check the unrolled and additional columns on a free vertex.
        for column in (0, width - 1):
            bad = inverse.numpy()
            bad[0, column] = np.nan
            inverse.copy_(bad)
            diag.zero_()
            launch()
            assert diag.numpy()[0, 0] > 0
            inverse.fill_(1)


def test_refinement_matches_surface_and_volume_element_forces():
    # The force-only kernel uses one scratch row per thread, independent
    # of the assembled factor storage and global element number.
    points = np.array(
        [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 1]], np.float32
    )
    volume = ej.SceneCfg(
        fem=ej.MeshCfg(
            positions=points, tets=[[0, 1, 2, 3], [1, 2, 3, 4]], pinned=[0], mass=1.0
        )
    ).to_model()
    sheet = _compile.shell(
        FibericFEM(), points[:3], [[0, 1, 2]], direction=[1, 0, 0], pinned_vertices=[0]
    )
    for model in (cloth(9, pinned=True, ground=False), sheet, volume):
        cfg = SimulationCfg(sweeps=3, solver=SolverSettings(refinement=True))
        sim = Simulation(model, cfg=cfg)
        sim.step()
        solver = sim.execution.solvers[0]
        assembly = solver.assembly
        data = assembly.data
        assert data.tetrahedral == (model is volume)
        assert not data.diagnostic.numpy().any()
        data.forces.zero_()
        assembly.call_factors()
        full = data.forces.numpy(expected=np.float32).copy()
        data.forces.zero_()
        if solver.refinement is None or solver.refinement.force is None:
            raise ValueError("Expected local refinement force")
        solver.refinement.force()
        actual = data.forces.numpy(expected=np.float32)
        assert np.isfinite(actual).all() and np.any(actual)
        np.testing.assert_allclose(actual, full, rtol=1e-5, atol=1e-6)
