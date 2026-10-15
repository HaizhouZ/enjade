"""Independent initialization oracles; only fixed-size allocation metadata may leave GPU."""

# ruff: noqa: E402
import sys
from types import SimpleNamespace
from unittest.mock import patch

sys.path[:0] = ["src", "examples"]
import numpy as np
import preparation_oracle as oracle
import franka_cloth as fixture
from vertex_lab.common import runtime as gpu
from vertex_lab.common import preparation as device
from vertex_lab.common.fields import Field
from vertex_lab.contact import preparation as spatial
from vertex_lab.assembly.preparation import build_compact_static_plan, material_plan
from vertex_lab.solver.runtime import Simulation


export = gpu.Tensor.numpy


def metadata_only(tensor):
    if tensor.ndim != 1 or tensor.shape[0] not in (3, 10) or tensor.dtype != "int32":
        raise AssertionError(
            f"Preparation downloaded a table: {tensor.shape}, {tensor.dtype}"
        )
    return export(tensor)


def check_primitives():
    rng = np.random.default_rng(13)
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
        ordering = device.Order(gpu.tensor(words))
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
                tree, levels = spatial.build_tree(rest, primitives)
                parents = spatial.parents(tree.view(1, len(tree), 4))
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
    model = SimpleNamespace(
        rest=rest,
        collision_vertex_mask=np.ones(len(rest), bool),
        collision_triangles=triangles,
        collision_edges=edges,
    )
    world = SimpleNamespace(
        model=model,
        storage_order=np.arange(len(rest)),
        n=len(rest),
        ni=len(integers),
        header=header,
    )
    for kind, primitives in enumerate((triangles, edges[:, 2:])):
        tree, levels = spatial.build_tree(rest, primitives)
        world.tree_specs = [(kind, len(tree), tuple(len(ids) for ids in levels))]
        batch = SimpleNamespace(
            size=1,
            worlds=[world],
            args=[integers],
            rest=gpu.tensor(rest),
            trees=[(tree, None, [(None, x) for x in levels], None)],
        )
        with patch.object(gpu.Tensor, "numpy", metadata_only):
            plan = spatial.query_plan(batch, 0)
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


def check_layouts():
    from vertex_lab.assembly.preparation import operation

    for pool in (64, 128, 8192):
        for occupied in (0, 8, 24, pool // 2 + 8, pool - 8, pool):
            expected = np.full(2 * pool // 8, -1, np.int8)

            def mark(node, base, span):
                if base >= occupied:
                    expected[node] = (span // 8).bit_length() - 1
                elif base + span > occupied:
                    mark(node * 2, base, span // 2)
                    mark(node * 2 + 1, base + span // 2, span // 2)
                    expected[node] = max(expected[node * 2], expected[node * 2 + 1])

            mark(1, 0, pool)
            actual = gpu.empty(len(expected), dtype=gpu.int8)
            operation("arena")(actual, pool, 8, occupied)
            np.testing.assert_array_equal(actual.numpy(), expected)
    for soft, bodies in ((0, 1), (1, 0), (95, 1), (97, 48), (2025, 10)):
        dofs = soft * 3 + bodies * 6
        units = np.r_[
            np.arange(0, soft * 3 + 1, 3), np.arange(soft * 3 + 6, dofs + 1, 6)
        ]
        expected = [0]
        for start, end in zip(units[:-1], units[1:]):
            if end - expected[-1] > 288:
                expected.append(int(start))
        expected.append(dofs)
        first = min(dofs - (soft // 96) * 288, 288 - 3 * (soft % 2))
        for step, reference in (
            (0.0, expected),
            (
                (soft + bodies) / 24,
                [
                    min(int(i * ((soft + bodies) / 24)), soft) * 3
                    + max(0, int(i * ((soft + bodies) / 24)) - soft) * 6
                    for i in range(24)
                ]
                + [dofs],
            ),
        ):
            bounds = gpu.empty(len(reference), dtype=gpu.int32)
            start = gpu.empty(dofs, dtype=gpu.int32)
            size = gpu.empty(dofs, dtype=gpu.int32)
            operation("work_plan")(bounds, start, size, soft, first, step)
            np.testing.assert_array_equal(bounds.numpy(), reference)
            expected_start, expected_size = (
                np.empty(dofs, np.int32),
                np.empty(dofs, np.int32),
            )
            for a, b in zip(units[:-1], units[1:]):
                expected_start[a:b], expected_size[a:b] = a, b - a
            np.testing.assert_array_equal(start.numpy(), expected_start)
            np.testing.assert_array_equal(size.numpy(), expected_size)
    print("PASS GPU allocator state and unchanged PCG work partitions", flush=True)


def check_materials():
    model, _ = fixture.build(15)
    models = [model.clone() for _ in range(3)]
    for w, current in enumerate(models):
        for field in ("tri_materials", "edge_bending_properties"):
            values = current.data[field].numpy()
            values[::3, 0] *= 1.25 + w
            values[1::5, 1] *= 2 + w
            current.data[field].copy_(values)
    sim = Simulation(models, sweeps=2)
    payloads = [
        {
            **{
                k: v.numpy() if isinstance(v, gpu.Tensor) else v
                for k, v in m.data.items()
            },
            "reference": m.rest.numpy() if isinstance(m.rest, gpu.Tensor) else m.rest,
        }
        for m in models
    ]
    integers = gpu.stack([w.args[0] for w in sim.worlds])
    floats = gpu.stack([w.args[1] for w in sim.worlds])
    reference = oracle.build_compact_static_plan(payloads)
    with patch.object(gpu.Tensor, "numpy", metadata_only):
        plan = build_compact_static_plan(payloads, integers, floats)
    for key in ("greps", "mreps", "gi", "records"):
        for actual, expected in zip(plan[key], reference[key]):
            np.testing.assert_array_equal(actual.numpy(), expected, err_msg=key)
    np.testing.assert_array_equal(
        plan["geometry_scale"].numpy(), reference["spec"].scales
    )
    for kind, scales in enumerate(reference["mat_scales"]):
        np.testing.assert_array_equal(
            plan["material_scale"].numpy()[kind, : len(scales)], scales
        )
    for batch in sim.runtime_batches:
        local = batch.compact_local
        current = batch.worlds[0].model
        reference_plan = oracle.build_compact_static_plan(
            [
                {
                    **{
                        k: v.numpy() if isinstance(v, gpu.Tensor) else v
                        for k, v in current.data.items()
                    },
                    "reference": current.rest.numpy()
                    if isinstance(current.rest, gpu.Tensor)
                    else current.rest,
                }
            ]
        )
        expected = oracle.material_plan(
            SimpleNamespace(values=local.values, plan=reference_plan, _run=local._run),
            current.soft_vertex_count,
        )
        with patch.object(gpu.Tensor, "numpy", metadata_only):
            actual = material_plan(local, current.soft_vertex_count)
        for name in expected:
            if name != "records":
                np.testing.assert_array_equal(
                    actual[name].numpy(), expected[name], err_msg=name
                )
    invalid = floats.clone()
    invalid[0, int(sim.worlds[0].header[Field.tri_materials])] = float("nan")
    try:
        with patch.object(gpu.Tensor, "numpy", metadata_only):
            build_compact_static_plan(payloads, integers, invalid)
    except ValueError as error:
        assert "Non-finite" in str(error)
    else:
        raise AssertionError("Nonfinite preparation accepted")
    invalid_topology = integers.clone()
    invalid_topology[0, int(sim.worlds[0].header[Field.tri_indices])] = (
        model.soft_vertex_count
    )
    try:
        with patch.object(gpu.Tensor, "numpy", metadata_only):
            build_compact_static_plan(payloads, invalid_topology, floats)
    except ValueError as error:
        assert "Rigid proxy" in str(error)
    else:
        raise AssertionError("Rigid proxy accepted in a material element")
    print(
        "PASS heterogeneous material/geometry IDs, scales, native ABI, adjacency and contributors",
        flush=True,
    )


if __name__ == "__main__":
    check_primitives()
    check_trees()
    check_isolated_queries()
    check_materials()
    check_layouts()
    print("PASS GPU initialization; no table readback", flush=True)
