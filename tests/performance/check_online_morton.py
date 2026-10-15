"""Independent swept bounds, Morton permutation and directed-query coverage."""

# ruff: noqa: E402
import sys

sys.path[:0] = ["src", "tests/performance"]
import numpy as np
from vertex_lab.aot.dispatch import kernel, runtime_library
from vertex_lab.common import preparation as device
from vertex_lab.common import runtime as gpu
from vertex_lab.common.fields import Field
from vertex_lab.common.launch import arguments_for
from vertex_lab.contact.preparation import build_tree, operation
from preparation_oracle import build_query_plan


def radix_tree(keys):
    order = np.argsort(keys, kind="stable")
    codes = [int(keys[i]) for i in order]
    tree, parents = [], []

    def visit(first, last, parent):
        node = len(tree)
        tree.append([-1, -1, -1, -1])
        parents.append(parent)
        if last - first == 1:
            tree[node][3] = int(keys[order[first]]) & 0xFFFFFFFF
        else:
            bit = (codes[first] ^ codes[last - 1]).bit_length() - 1
            middle = next(i for i in range(first + 1, last) if (codes[i] >> bit) & 1)
            tree[node][0] = visit(first, middle, node)
            tree[node][1] = visit(middle, last, node)
        tree[node][2] = len(tree)
        return node

    visit(0, len(order), -1)
    return np.array(tree, np.int32), np.array(parents, np.int32)


def check(count, worlds, kind, curved, *, query=True, coincident=False):
    rng = np.random.default_rng(count + kind)
    n = 3 * count + 4
    triangles = np.arange(3 * count, dtype=np.int32).reshape(-1, 3)
    edges = triangles[:, :2]
    primitives = triangles if kind == 0 else edges
    ni, nf = 65 + 7 * count + n, 3 * n
    integer = np.zeros((worlds, ni), np.int32)
    integer[:, Field.surface_tri_indices] = 65
    integer[:, 65 : 65 + 3 * count] = triangles.ravel()
    integer[:, Field.surface_edge_indices] = 65 + 3 * count
    integer[:, 65 + 3 * count : 65 + 7 * count] = np.tile(edges, (1, 2)).ravel()
    integer[:, Field.collision_vertex_count] = n
    integer[:, Field.collision_vertices] = 65 + 7 * count
    integer[:, 65 + 7 * count :] = np.arange(n)
    q = rng.integers(-64, 64, size=(worlds, n, 3)).astype(np.float32) / 1024
    delta = (
        rng.integers(-8, 8, size=(worlds, n, 4 if curved else 3)).astype(np.float32)
        / 1024
    )
    if curved:
        delta[:, :, 3] = abs(delta[:, :, 3])
    if coincident:
        q.fill(0)
        delta.fill(0)
    tree, levels = build_tree(gpu.tensor(q[0]), gpu.tensor(primitives))
    initial = tree.numpy()
    trees = gpu.stack([tree.clone() for _ in range(worlds)])
    leaves = gpu.stack([levels[0] for _ in range(worlds)])
    bounds = gpu.empty((worlds, len(tree), 2, 3))
    leaf_bounds = gpu.empty((worlds, count, 2, 3))
    ids = gpu.empty((worlds, count), dtype=gpu.int32)
    refit = kernel("contact.spatial.morton_refit_program", kind, curved, False)
    refit(
        *arguments_for(
            refit,
            dict(
                I=gpu.tensor(integer),
                F=gpu.zeros((worlds, nf)),
                Q=gpu.tensor(q),
                Tree=trees,
                Level=leaves,
                Bounds=bounds,
                predict=0,
                LeafBounds=leaf_bounds,
                LeafIds=ids,
                Delta=gpu.tensor(delta),
            ),
        )
    )
    keys, extent = (
        gpu.empty((worlds, count), dtype=gpu.int64),
        gpu.empty((worlds, 4)),
    )
    plans = gpu.tensor(
        np.stack(
            [
                build_query_plan(
                    initial,
                    np.arange(n if kind == 0 else count),
                    8 if kind == 0 else 2,
                    symmetric=kind == 1,
                )
            ]
            * worlds
        )
    )
    sizes = gpu.full((worlds,), 123, dtype=gpu.int32)
    parents = gpu.empty((worlds, len(tree)), dtype=gpu.int32)
    original_keys = []
    for w in range(worlds):
        operation("morton_extent")(leaf_bounds[w], extent[w])
        order = device.Order(
            keys[w],
            initializer=(
                operation("morton_order"),
                (leaf_bounds[w], ids[w], extent[w]),
            ),
        )
        order()
        original_keys.append(keys[w].numpy())
        scratch = bounds[w].view(gpu.int32).view(len(tree), 6)
        counters = keys[w].view(gpu.int32).view(-1)
        # Rebuild in the same allocation: topology overwrites the old bounds,
        # and consumed keys become arrival counters after every sort.
        for _ in range(3):
            order()
            operation("radix_topology")(keys[w], order.result, scratch)
            operation("radix_preorder", kind)(
                scratch,
                order.result,
                ids[w],
                trees[w],
                parents[w],
                leaves[w],
                counters,
                plans[w],
            )
            operation("radix_bounds", kind)(
                leaf_bounds[w],
                order.result,
                leaves[w],
                trees[w],
                parents[w],
                bounds[w],
                counters,
                plans[w],
                sizes[w : w + 1],
            )
    actual_trees, actual_bounds, actual_plans = (
        trees.numpy(),
        bounds.numpy(),
        plans.numpy(),
    )
    assert not sizes.numpy().any()
    start, end = np.minimum(q, q + delta[:, :, :3]), np.maximum(q, q + delta[:, :, :3])
    if curved:
        start -= delta[:, :, 3:]
        end += delta[:, :, 3:]
    for w in range(worlds):
        expected_tree, expected_parents = radix_tree(original_keys[w])
        np.testing.assert_array_equal(actual_trees[w], expected_tree)
        np.testing.assert_array_equal(parents[w].numpy(), expected_parents)
        np.testing.assert_array_equal(
            np.sort(actual_trees[w, leaves[w].numpy(), 3]), np.arange(count)
        )
        expected = np.empty_like(actual_bounds[w])
        for node in range(len(tree) - 1, -1, -1):
            a, b, _, primitive = actual_trees[w, node]
            if primitive >= 0:
                expected[node, 0] = start[w, primitives[primitive]].min(0)
                expected[node, 1] = end[w, primitives[primitive]].max(0)
            else:
                expected[node, 0] = np.minimum(expected[a, 0], expected[b, 0])
                expected[node, 1] = np.maximum(expected[a, 1], expected[b, 1])
        np.testing.assert_array_equal(actual_bounds[w], expected)
        sorted_ids = np.sort(original_keys[w]) & np.int64(0xFFFFFFFF)
        np.testing.assert_array_equal(actual_trees[w, leaves[w].numpy(), 3], sorted_ids)
        if kind == 1:
            np.testing.assert_array_equal(
                actual_plans[w, :count, 0], actual_trees[w, leaves[w].numpy(), 3]
            )
            np.testing.assert_array_equal(
                actual_plans[w, :count, 1], leaves[w].numpy() + 1
            )
        parts = 8 if kind == 0 else 2
        intervals = actual_plans[w, -parts:]
        assert np.all(intervals[:-1, 1] <= intervals[1:, 0])
        assert intervals[0, 0] >= 0 and intervals[-1, 1] == len(tree)
        assert np.all(intervals[:, 0] <= intervals[:, 1])
        # Every leaf occurs in exactly one interval, including repeated cuts
        # when there are fewer leaves than query parts.
        ownership = (leaves[w].numpy()[:, None] >= intervals[:, 0]) & (
            leaves[w].numpy()[:, None] < intervals[:, 1]
        )
        assert np.all(ownership.sum(1) == 1)
    if not query:
        return
    # Exhaustive current swept-AABB predicates, using no implementation traversal.
    cap = max(4096, n * count)
    query_rows = gpu.empty((worlds, cap, 2), dtype=gpu.int32)
    sizes.zero_()
    counts = gpu.zeros((worlds, 3), dtype=gpu.int32)
    settings = gpu.zeros((worlds, 14))
    settings[:, 1] = 0.001
    query = runtime_library().select(
        "contact.dat_queries.group_query_program", kind, curved
    )
    query(
        *arguments_for(
            query,
            dict(
                I=gpu.tensor(integer),
                F=gpu.zeros((worlds, nf)),
                Q=gpu.tensor(q),
                Rest=gpu.tensor(q),
                Count=counts,
                Keys=gpu.zeros((worlds, cap, 2), dtype=gpu.int32),
                Settings=settings,
                Tree=trees,
                Bounds=bounds,
                Cache=gpu.empty((worlds, cap, 4), dtype=gpu.int32),
                Axes=gpu.empty((worlds, cap, 4)),
                Dirty=gpu.ones((worlds, n), dtype=gpu.int32),
                NodeDirty=gpu.ones((worlds, len(tree)), dtype=gpu.int32),
                Control=gpu.ones((worlds, 6), dtype=gpu.int32),
                slack=0.0,
                predict=0,
                QueryLeafPairs=query_rows,
                QueryRows=query_rows,
                QuerySizes=sizes,
                Motion=gpu.zeros((worlds, n)),
                Physical=settings,
                Delta=gpu.tensor(delta),
                jobs=n if kind == 0 else count,
                node_offset=0,
                QueryPlan=plans,
            ),
        )
    )
    assert not counts.numpy()[:, 2].any()
    for w, size in enumerate(sizes.numpy()):
        expected = []
        leaf_nodes = leaves[w].numpy()
        for left in range(n if kind == 0 else count):
            own = (
                np.array([left])
                if kind == 0
                else primitives[actual_trees[w, leaf_nodes[left], 3]]
            )
            lo, hi = (
                (start[w, own].min(0), end[w, own].max(0))
                if kind == 0
                else actual_bounds[w, leaf_nodes[left]]
            )
            for right in range(count):
                node = leaf_nodes[right]
                primitive = actual_trees[w, node, 3]
                if kind == 1 and right <= left:
                    continue
                if np.intersect1d(own, primitives[primitive]).size:
                    continue
                if np.all(lo <= actual_bounds[w, node, 1] + 0.001001) and np.all(
                    hi >= actual_bounds[w, node, 0] - 0.001001
                ):
                    expected.append(
                        (left, primitive)
                        if kind == 0
                        else (int(leaf_nodes[left]), int(node))
                    )
        assert sorted(map(tuple, query_rows[w, : int(size)].numpy())) == sorted(
            expected
        ), (count, worlds, kind, w)


if __name__ == "__main__":
    for leaves in (1, 2, 3, 17, 129):
        for kind in (0, 1):
            for curved in (False, True):
                check(leaves, 3, kind, curved)
    for leaves in (1025, 4096):
        for kind in (0, 1):
            for coincident in (False, True):
                check(leaves, 3, kind, True, query=False, coincident=coincident)
    print(
        "PASS online Morton bounds, repeated rebuilds, coincident keys, "
        "heterogeneous worlds, query intervals and exhaustive VT/EE coverage"
    )
