from dataclasses import dataclass
from typing import Any

"""Independent initialization oracles; only fixed-size allocation metadata may leave GPU."""

# ruff: noqa: E402
import sys
from unittest.mock import patch

sys.path[:0] = ["src", "examples"]
import franka_cloth as fixture
import numpy as np
import preparation_oracle as oracle

from enjade.common import prepare as device
from enjade.common import runtime as gpu
from enjade.common.fields import Field
from enjade.contact.runtime_dat import SearchTreeAlgo
from enjade.contact.runtime import TreeBuildAlgo, QueryPlanAlgo
from cuda.bindings import driver as cuda
from cutlass import cute
from enjade.aot.dispatch import programs
from enjade.solver.runtime import Simulation, SimulationCfg
from enjade.contact.data import SearchData
from enjade.solver.data import IntegrationData

export = gpu.Tensor.numpy


@dataclass
class QueryModel:
    rest: Any
    collision_vertex_mask: Any
    collision_triangles: Any
    collision_edges: Any

    def collision_surfaces(self):
        return self.collision_triangles, self.collision_edges


@dataclass
class QueryWorld:
    model: Any
    storage_order: Any
    n: Any
    ni: Any
    header: Any
    tree_specs: Any = None


def metadata_only(tensor):
    if tensor.ndim != 1 or tensor.shape[0] > 10 or tensor.dtype != "int32":
        raise AssertionError(
            f"Preparation downloaded a table: {tensor.shape}, {tensor.dtype}"
        )
    return export(tensor)


def check_primitives():
    rng = np.random.default_rng(13)
    for n in (6, 129):
        keys = rng.integers(0, 2**32, size=(n, 2), dtype=np.uint32)
        keys[:3] = [[0xFFFFFFFF, 0], [0, 0], [0x80000000, 0]]
        expected = np.lexsort((np.arange(n), keys[:, 1], keys[:, 0]))
        np.testing.assert_array_equal(device.order(gpu.tensor(keys)).numpy(), expected)
    for n in (0, 1, 17, 128, 129, 3137):
        keys = rng.integers(0, 10, size=(n, 3), dtype=np.uint32)
        expected = np.lexsort((np.arange(n), keys[:, 2], keys[:, 1], keys[:, 0]))
        np.testing.assert_array_equal(device.order(gpu.tensor(keys)).numpy(), expected)
        words = rng.integers(-10, 10, size=n, dtype=np.int64)
        if n >= 3:
            words[:3] = [
                np.iinfo(np.int64).min,
                np.iinfo(np.int64).max,
                np.iinfo(np.int64).max,
            ]
        ordering = device.OrderAlgo(gpu.tensor(words))
        for _ in range(3):
            ordering()
            np.testing.assert_array_equal(
                ordering.result.numpy(), np.argsort(words, kind="stable")
            )
        values = rng.integers(0, 4, size=n, dtype=np.int32)
        np.testing.assert_array_equal(
            device.scan(gpu.tensor(values)).numpy(), np.cumsum(values)
        )
        meta = gpu.zeros(3, dtype=gpu.int32)
        reps, ids = device.unique(gpu.tensor(keys), meta, 0)
        _, first, inverse = np.unique(
            keys, axis=0, return_index=True, return_inverse=True
        )
        np.testing.assert_array_equal(reps.numpy()[: int(meta.numpy()[0])], first)
        np.testing.assert_array_equal(ids.numpy(), inverse)
    print(
        "PASS device stable lexicographic sort, hierarchical scan and unique",
        flush=True,
    )


def check_trees():
    rng = np.random.default_rng(937)
    for n in (0, 1, 2, 3, 5, 13, 63, 257, 3000):
        for arity in (2, 3):
            rest = (
                rng.integers(-4, 5, size=(max(1, n) * arity, 3)).astype(np.float32) / 7
            )
            primitives = np.arange(n * arity, dtype=np.int32).reshape(n, arity)
            expected, expected_levels = oracle.build_tree(rest, primitives)
            with patch.object(gpu.Tensor, "numpy", metadata_only):
                built = TreeBuildAlgo(gpu.tensor(rest), gpu.tensor(primitives))
                tree, levels = built.Tree, built.levels
                search = SearchTreeAlgo.__new__(SearchTreeAlgo)
                search.Tree = tree.view(1, len(tree), 4)
                search.Parents = gpu.full((1, len(tree)), -1, dtype="int32")
                programs().contact.dat_search.parents(
                    cute.runtime.from_dlpack(search.Parents).mark_layout_dynamic(leading_dim=1),
                    cute.runtime.from_dlpack(search.Tree).mark_layout_dynamic(leading_dim=2),
                    cuda.CUstream(gpu.current_stream().cuda_stream))
                parents = search.Parents
            np.testing.assert_array_equal(tree.numpy(), expected)
            assert len(levels) == len(expected_levels)
            for actual, reference in zip(levels, expected_levels):
                np.testing.assert_array_equal(actual.numpy(), reference)
            reference_parent = np.full(len(tree), -1, np.int32)
            for node, row in enumerate(expected):
                if row[3] < 0:
                    for child in row[:2]:
                        if child >= 0:
                            reference_parent[child] = node
            np.testing.assert_array_equal(parents.numpy()[0], reference_parent)
    print("PASS stable median BVH, escape, refit levels and parents", flush=True)


def check_isolated_queries():
    rng = np.random.default_rng(93)
    rest = rng.normal(size=(23, 3)).astype(np.float32)
    triangles = np.array([[0, 1, 2], [3, 4, 5], [0, 2, 5]], np.int32)
    edges = np.array([[0, 1, 0, 2], [0, 1, 3, 4], [0, 1, 1, 5]], np.int32)
    header = np.zeros(65, np.int32)
    header[Field.surface_tri_indices] = 65
    header[Field.collision_vertices] = 65 + triangles.size
    header[Field.collision_vertex_count] = len(rest)
    integers = gpu.tensor(
        np.r_[header, triangles.ravel(), np.arange(len(rest), dtype=np.int32)]
    )
    model = QueryModel(
        rest=rest,
        collision_vertex_mask=np.ones(len(rest), bool),
        collision_triangles=triangles,
        collision_edges=edges,
    )
    world = QueryWorld(
        model=model,
        storage_order=np.arange(len(rest)),
        n=len(rest),
        ni=len(integers),
        header=header,
    )
    for kind, primitives in enumerate((triangles, edges[:, 2:])):
        built = TreeBuildAlgo(gpu.tensor(rest), gpu.tensor(primitives))
        tree, levels = built.Tree, built.levels
        world.tree_specs = [(kind, len(tree), tuple(len(ids) for ids in levels))]
        data = SearchData()
        data.world, data.worlds, data.rest = world, 1, gpu.tensor(rest)
        data.trees = [(tree, levels)]
        integration = IntegrationData[gpu.Tensor]()
        integration.integers = integers.view(1, -1)
        with patch.object(gpu.Tensor, "numpy", metadata_only):
            plan = QueryPlanAlgo(data, 0, integration=integration).result
        reference_tree, _ = oracle.build_tree(rest, primitives)
        ids = oracle.query_order(world, kind, reference_tree)
        expected = oracle.build_query_plan(
            reference_tree, ids, 8 if kind == 0 else 2, symmetric=kind == 1
        )
        np.testing.assert_array_equal(plan.numpy()[0], expected)
    print(
        "PASS VT leaf/isolated Morton order and EE symmetric query intervals",
        flush=True,
    )


def check_shell_validation():
    from enjade.model.scene import Model, _validate_shell_thickness

    # Tetrahedron owns vertices 0–3; vertex 4 belongs only to a shell.
    tet = gpu.tensor(np.array([[0, 1, 2, 3]], np.int32))
    shell = gpu.tensor(np.array([[0, 1, 4]], np.int32))
    interior = gpu.tensor(np.array([[0, 1, 2]], np.int32))
    empty = gpu.tensor(np.empty((0, 4), np.int32))
    for triangles, tets, thickness, expected in (
        (shell, tet, np.array([0, 0, 0, 0, 1e-100], np.float64), 0),
        (shell, tet, np.zeros(5, np.float64), 1),
        (interior, tet, np.zeros(5, np.float32), 0),
        (interior, empty, np.zeros(5, np.float32), 1),
        (gpu.tensor(np.array([[0, 1, 99]], np.int32)), tet, np.ones(5, np.float32), 0),
    ):
        flag = gpu.zeros(6, dtype=gpu.int32)
        with patch.object(gpu.Tensor, "numpy", metadata_only):
            _validate_shell_thickness(triangles, tets, gpu.tensor(thickness), 5, flag, True)
            assert int(flag.numpy()[2]) == expected
    flag = gpu.zeros(6, dtype=gpu.int32)
    with patch.object(gpu.Tensor, "numpy", metadata_only):
        _validate_shell_thickness(shell, tet, gpu.zeros(5), 5, flag, False)
        assert int(flag.numpy()[2]) == 1
    points = gpu.tensor(np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], np.float32))
    triangles = gpu.tensor(np.array([[0, 1, 2]], np.int32))
    try:
        with patch.object(gpu.Tensor, "numpy", metadata_only):
            Model.mesh(points, triangles)
    except ValueError as error:
        assert str(error).startswith("Shell meshes require collision_thickness=thickness/2")
    else:
        raise AssertionError("Missing shell thickness accepted")
    points5 = gpu.tensor(np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0],
                                   [0, 0, 1], [0, 1, 1]], np.float32))
    with patch.object(gpu.Tensor, "numpy", metadata_only):
        solid = Model.mesh(points5, interior, tet)
        solid.validate()
        try:
            Model.mesh(points5, shell, tet)
        except ValueError as error:
            assert str(error).startswith("Shell meshes require collision_thickness=thickness/2")
        else:
            raise AssertionError("Mixed shell thickness accepted when absent")
        model = Model.mesh(points, triangles, collision_thickness=0.01)
        model.data.collision_thickness = gpu.tensor(np.full(3, 1e-100, np.float64))
        assert model.validate() is None
        assert model.max_collision_thickness == 1e-100
        tiny_sim = Simulation(model, cfg=SimulationCfg(sweeps=1))
        assert tiny_sim.worlds[0].collision_padding == 2e-100
        model.data.collision_thickness = gpu.tensor(np.zeros(3, np.float64))
        try:
            model.validate()
        except ValueError as error:
            assert str(error).startswith("Shell collision half-thickness must be positive")
        else:
            raise AssertionError("Zero shell thickness accepted")
    print("PASS device shell membership and positive half-thickness", flush=True)


def check_work_partitions():

    for soft, bodies in ((0, 1), (1, 0), (95, 1), (97, 48), (2025, 10)):
        dofs = soft * 3 + bodies * 6
        units = np.r_[
            np.arange(0, soft * 3 + 1, 3), np.arange(soft * 3 + 6, dofs + 1, 6)
        ]
        # Initial partitions split units evenly subject to the 288-DOF block cap.
        # Contact-dependent balancing is checked separately by check_pcg_balance.
        for blocks in (1, 2, 24, soft + bodies + 1):
            if blocks * 288 < dofs:
                continue  # Production never allocates fewer blocks than this cap.
            reference = np.maximum(
                units[np.arange(blocks + 1) * (soft + bodies) // blocks],
                dofs - 288 * (blocks - np.arange(blocks + 1)),
            )
            bounds = gpu.empty(blocks + 1, dtype=gpu.int32)
            start = gpu.empty(dofs, dtype=gpu.int32)
            size = gpu.empty(dofs, dtype=gpu.int32)
            programs().assembly.bsr.runtime.work_plan(
                bounds.as_cute(0), start.as_cute(0), size.as_cute(0), 6, soft,
                cuda.CUstream(gpu.current_stream().cuda_stream),
            )
            np.testing.assert_array_equal(bounds.numpy(), reference)
            expected_start, expected_size = (
                np.empty(dofs, np.int32),
                np.empty(dofs, np.int32),
            )
            for a, b in zip(units[:-1], units[1:]):
                expected_start[a:b], expected_size[a:b] = a, b - a
            np.testing.assert_array_equal(start.numpy(), expected_start)
            np.testing.assert_array_equal(size.numpy(), expected_size)
    print("PASS complete-unit PCG initialization partitions", flush=True)


def check_materials():
    model, _ = fixture.build(15)
    models = [model.clone() for _ in range(3)]
    for world, current in enumerate(models):
        for value in (current.data.tri_materials, current.data.edge_bending_properties):
            values = value.numpy()
            values[::3, 0] *= 1.25 + world
            values[1::5, 1] *= 2 + world
            value.copy_(values)
    with patch.object(gpu.Tensor, "numpy", metadata_only):
        sim = Simulation(models[0], num_envs=len(models), cfg=SimulationCfg(sweeps=2))
        for i, item in enumerate(models[1:], 1):
            sim.replace_world(i, item, None, None)
    for batch, solver in zip(sim.runtime_batches, sim.solvers, strict=True):
        current = batch.worlds[0].model
        plan = batch.local_data.plan
        elements = plan.elements.numpy()
        tri = current.data.tri_indices.numpy()
        edges = current.data.edge_indices.numpy()
        valid_edges = edges[np.all(edges >= 0, axis=1)]
        np.testing.assert_array_equal(elements[:len(tri), :3], tri)
        np.testing.assert_array_equal(elements[:len(tri), 4], 0)
        np.testing.assert_array_equal(elements[len(tri):, :4], valid_edges)
        np.testing.assert_array_equal(elements[len(tri):, 4], 1)
        np.testing.assert_array_equal(plan.material_error.numpy(), 0)
        np.testing.assert_array_equal(
            elements[:len(tri), 7:11].view(np.float32),
            current.data.tri_poses.numpy().reshape(-1, 4),
        )
        np.testing.assert_allclose(
            elements[:len(tri), 16].view(np.float32),
            current.data.tri_areas.numpy(), rtol=1e-6, atol=0,
        )
        np.testing.assert_allclose(
            elements[:len(tri), 11:14].copy().view(np.float32),
            current.data.tri_materials.numpy()[:, :3], rtol=1e-6, atol=0,
        )
        valid = np.all(edges >= 0, axis=1)
        edge_records = elements[len(tri):]
        edge_geometry = np.column_stack((
            current.data.edge_rest_length.numpy()[valid],
            current.data.edge_rest_angle.numpy()[valid],
        ))
        np.testing.assert_allclose(
            edge_records[:, 7:9].copy().view(np.float32), edge_geometry,
            rtol=1e-6, atol=0,
        )
        np.testing.assert_allclose(
            edge_records[:, 11:13].copy().view(np.float32),
            current.data.edge_bending_properties.numpy()[valid], rtol=1e-6, atol=0,
        )
        # The CSR adjacency and contribution lists must represent exactly the
        # same unordered vertex pairs as an independent element enumeration.
        material = solver.assembly.material
        pairs = material.pairs.numpy()
        offsets = material.contributions.numpy()
        sources = material.sources.numpy()
        expected = {}
        for element, row in enumerate(elements):
            corners = 3 if row[4] == 0 else 4
            for i in range(corners):
                for j in range(i, corners):
                    a, b = int(row[i]), int(row[j])
                    key = min(a, b), max(a, b)
                    source = element * 16 + (4 * i + j if a <= b else 4 * j + i)
                    expected.setdefault(key, []).append(source)
        assert len(pairs) == len(offsets) - 1
        actual = {}
        for index, pair in enumerate(pairs):
            key = tuple(map(int, pair))
            entries = sources[offsets[index]:offsets[index + 1]]
            if len(entries):
                actual[key] = sorted(map(int, entries))
        assert actual == {key: sorted(values) for key, values in expected.items()}
        rows, columns = material.rows.numpy(), material.columns.numpy()
        for vertex in range(current.soft_vertex_count):
            neighbors = {b if a == vertex else a for a, b in expected if a == vertex or b == vertex}
            assert set(map(int, columns[rows[vertex]:rows[vertex + 1]])) == neighbors
    # Validation must reject non-finite material and out-of-range topology at
    # the public model boundary, before preparation kernels access the data.
    invalid = model.clone()
    invalid.data.tri_materials[0, 0] = float("nan")
    try:
        invalid.validate()
    except ValueError:
        pass
    else:
        raise AssertionError("Nonfinite material accepted")
    invalid = model.clone()
    invalid.data.tri_indices[0, 0] = invalid.soft_vertex_count
    try:
        invalid.validate()
    except ValueError:
        pass
    else:
        raise AssertionError("Out-of-range material vertex accepted")
    print("PASS packed material records, independent adjacency, source ownership and input validation")


if __name__ == "__main__":
    check_primitives()
    check_trees()
    check_isolated_queries()
    check_materials()
    check_shell_validation()
    check_work_partitions()
    print("PASS GPU initialization; no table readback", flush=True)
