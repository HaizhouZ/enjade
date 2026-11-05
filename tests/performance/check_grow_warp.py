"""Independent CPU oracle for shared and ancestor BVH growth (W1/W8)."""

# ruff: noqa: E402
import sys

import numpy as np

from vertex_lab.common import runtime as rt

sys.path.insert(0, "src")
from vertex_lab.aot.dispatch import programs
from vertex_lab.common.fields import Field
from vertex_lab.contact.data import SearchData
from vertex_lab.contact.runtime_dat import SearchTreeAlgo
from vertex_lab.solver.data import IntegrationData


def device(x):
    return rt.tensor(x.copy(), device="cuda")


def tree(leaves):
    nodes, parents, leaf_ids = [], [], []

    def visit(lo, hi, parent):
        node = len(nodes)
        nodes.append([-1, -1, -1, -1])
        parents.append(parent)
        if hi - lo == 1:
            nodes[node][3] = lo
            leaf_ids.append(node)
        else:
            mid = (lo + hi) // 2
            nodes[node][0] = visit(lo, mid, node)
            nodes[node][1] = visit(mid, hi, node)
        nodes[node][2] = len(nodes)
        return node

    visit(0, leaves, -1)
    return tuple(np.asarray(a, np.int32) for a in (nodes, parents, leaf_ids))


def check_grow(leaves):
    rng = np.random.default_rng(831)
    nodes, parent, leaf = tree(leaves)
    nn, n, ni = len(nodes), leaves * 3, 300 + leaves * 4
    depth = np.zeros(nn, np.int32)
    for node in range(1, nn):
        depth[node] = depth[parent[node]] + 1
    levels = [leaf] + [
        np.flatnonzero((depth == d) & (nodes[:, 3] < 0))
        for d in range(depth.max() - 1, -1, -1)
    ]
    lengths = tuple(len(ids) for ids in levels)
    level_order = np.concatenate(levels)
    for worlds in (1, 8):
        for kind, curved in ((0, False), (0, True), (1, False), (1, True)):
            integer = np.zeros((worlds, ni), np.int32)
            integer[
                :,
                Field.surface_tri_indices if kind == 0 else Field.surface_edge_indices,
            ] = 256
            primitive = np.arange(leaves * 3, dtype=np.int32).reshape(leaves, 3)
            if kind == 1:
                primitive = np.column_stack(
                    (np.zeros((leaves, 2), np.int32), primitive[:, :2])
                )
            integer[:, 256 : 256 + primitive.size] = primitive.reshape(-1)
            ids = primitive if kind == 0 else primitive[:, 2:]
            q = rng.normal(size=(worlds, n, 3)).astype(np.float32)
            bounds = np.empty((worlds, nn, 2, 3), np.float32)
            bounds[:, :, 0] = np.inf
            bounds[:, :, 1] = -np.inf
            # Distinct node addresses and leaf orders expose accidental world0
            # parent/leaf addressing. Grow does not consume traversal escapes.
            world_nodes, world_parents, world_leaves, world_levels = [], [], [], []
            for w in range(worlds):
                remap = rng.permutation(nn).astype(np.int32)
                permuted_nodes = np.empty_like(nodes)
                permuted_nodes[remap] = nodes
                permuted_parents = np.full_like(parent, -1)
                live = parent >= 0
                permuted_parents[remap[live]] = remap[parent[live]]
                world_nodes.append(permuted_nodes)
                world_parents.append(permuted_parents)
                world_leaves.append(remap[leaf][rng.permutation(leaves)])
                remapped_levels = remap[level_order]
                world_levels.append(remapped_levels)
                # The shared schedule reads children, while ancestor walks use parents.
                for column in (0, 1):
                    internal = nodes[:, column] >= 0
                    permuted_nodes[remap[internal], column] = remap[
                        nodes[internal, column]
                    ]
            world_nodes = np.asarray(world_nodes)
            world_parents = np.asarray(world_parents)
            world_leaves = np.asarray(world_leaves)
            level_map = device(np.asarray(world_levels))
            for step in range(5):
                delta = (
                    rng.normal(size=(worlds, n, 4 if curved else 3)) * 0.05
                ).astype(np.float32)
                if curved:
                    delta[:, :, 3] = np.abs(delta[:, :, 3])
                dirty = (rng.random((worlds, n)) > 0.7).astype(np.int32)
                if step == 0:
                    dirty.fill(1)
                ctrl = np.ones((worlds, 6), np.int32)
                if step == 4:
                    ctrl[::2, 0] = 0
                flags = np.zeros((worlds, nn + 2), np.int32)
                flags[:, :2] = 31
                expected_b, expected_f = bounds.copy(), flags.copy()
                for w in range(worlds):
                    if not ctrl[w, 0]:
                        continue
                    for node0 in world_leaves[w]:
                        vertices = ids[world_nodes[w, node0, 3]]
                        if not dirty[w, vertices].any():
                            continue
                        x = q[w, vertices]
                        y = x + delta[w, vertices, :3]
                        curve = delta[w, vertices, 3:4] if curved else np.float32(0)
                        lo = np.min(np.minimum(x, y) - curve, axis=0)
                        hi = np.max(np.maximum(x, y) + curve, axis=0)
                        outside = (lo < bounds[w, node0, 0]).any() or (
                            hi > bounds[w, node0, 1]
                        ).any()
                        lo, hi = lo - np.float32(0.01), hi + np.float32(0.01)
                        node = node0
                        while node >= 0:
                            expected_f[w, 2 + node] = 1
                            if outside:
                                expected_b[w, node, 0] = np.minimum(
                                    expected_b[w, node, 0], lo
                                )
                                expected_b[w, node, 1] = np.maximum(
                                    expected_b[w, node, 1], hi
                                )
                            node = world_parents[w, node]
                for small in (False, True):
                    owner = SearchTreeAlgo.__new__(SearchTreeAlgo)
                    owner.Tree = device(world_nodes)
                    owner.Bounds = device(bounds)
                    owner.Dop = rt.zeros((worlds, leaves, 6, 2))
                    owner.Leaf = device(world_leaves)
                    owner.Parents = device(world_parents)
                    owner.node_offset = 2
                    owner.data = SearchData()
                    owner.data.control = device(ctrl)
                    owner.data.vertex_dirty = device(dirty)
                    owner.data.node_dirty = device(flags)
                    owner.data.query_sizes = rt.ones(worlds, dtype=rt.int32)
                    owner.data.search_delta = device(delta)
                    owner.data.slack = 0.01
                    owner.integration = IntegrationData(
                        integers=device(integer), positions=device(q)
                    )
                    kernels = programs().contact.dat_search
                    if small:
                        owner.Levels = level_map
                        owner.LevelRanges = rt.tensor(
                            [(count, sum(lengths[:i])) for i, count in enumerate(lengths)],
                            dtype="int32",
                        )
                        call = kernels.bind_kernel_query_grow_small(owner, kind, curved, True, False)
                    else:
                        call = kernels.bind_kernel_query_grow_warp(owner, kind, 128, curved, False)
                    call()
                    np.testing.assert_array_equal(owner.Bounds.numpy(), expected_b)
                    np.testing.assert_array_equal(owner.data.node_dirty.numpy(), expected_f)
                    assert not owner.data.query_sizes.numpy().any()
                bounds = expected_b
                q += delta[:, :, :3]


def check_refit():
    from preparation_oracle import build_tree

    rng = np.random.default_rng(712)
    for leaves in (1, 17, 512):
        n = 3 * leaves
        ids = np.arange(n, dtype=np.int32).reshape(leaves, 3)
        for kind in (0, 1):
            primitives = ids if kind == 0 else ids[:, :2]
            topology, levels = build_tree(rng.normal(size=(n, 3)), primitives)
            nn = len(topology)
            for worlds in (1, 8):
                integers = np.zeros((worlds, 64 + 4 * leaves), np.int32)
                field = (
                    Field.surface_tri_indices
                    if kind == 0
                    else Field.surface_edge_indices
                )
                integers[:, field] = 64
                packed = ids if kind == 0 else np.column_stack((primitives, primitives))
                integers[:, 64 : 64 + packed.size] = packed.reshape(-1)
                q = rng.normal(size=(worlds, n, 3)).astype(np.float32)
                future = rng.normal(size=(worlds, n, 3)).astype(np.float32)
                for curved in (False, True):
                    delta = rng.normal(size=(worlds, n, 4 if curved else 3)).astype(
                        np.float32
                    )
                    if curved:
                        delta[:, :, 3] = np.abs(delta[:, :, 3])
                    for predict in (0, 1):
                        endpoint = future if predict else q + delta[:, :, :3]
                        bend = delta[:, :, 3:] if curved else np.float32(0)
                        low, high = (
                            np.minimum(q, endpoint) - bend,
                            np.maximum(q, endpoint) + bend,
                        )
                        expected = np.empty((worlds, nn, 2, 3), np.float32)
                        for node in range(nn - 1, -1, -1):
                            a, b, _, primitive = topology[node]
                            if primitive >= 0:
                                vertices = primitives[primitive]
                                expected[:, node, 0] = low[:, vertices].min(axis=1)
                                expected[:, node, 1] = high[:, vertices].max(axis=1)
                            else:
                                expected[:, node, 0] = np.minimum(
                                    expected[:, a, 0], expected[:, b, 0]
                                )
                                expected[:, node, 1] = np.maximum(
                                    expected[:, a, 1], expected[:, b, 1]
                                )
                        bounds = rt.empty(expected.shape)
                        sizes = rt.ones(worlds, dtype=rt.int32)
                        tree_data = device(np.broadcast_to(topology, (worlds, nn, 4)))
                        owner = SearchTreeAlgo.__new__(SearchTreeAlgo)
                        owner.Tree, owner.Bounds = tree_data, bounds
                        owner.Dop = rt.empty((worlds, leaves, 6, 2))
                        owner.data = SearchData()
                        owner.data.search_delta = device(delta)
                        owner.data.query_sizes = sizes
                        owner.integration = IntegrationData(
                            integers=device(integers),
                            scalars=device(future.reshape(worlds, -1)),
                            positions=device(q),
                        )
                        owner.predict = predict
                        kernels = programs().contact.dat_search
                        for level, nodes in enumerate(levels):
                            owner.ArgAllLevel = device(np.broadcast_to(nodes, (worlds, len(nodes))))
                            kernels.bind_kernel_refit(
                                owner, kind, level == 0, 128, curved, False, True
                            )()
                        np.testing.assert_array_equal(bounds.numpy(), expected)
                        assert not sizes.numpy().any()
    print(
        "PASS refit exact swept leaf/internal bounds and query reset; W1/W8, prediction/outer, curved/linear"
    )


if __name__ == "__main__":
    check_refit()
    for leaves in (1, 17, 512):
        check_grow(leaves)
    print(
        "PASS: shared/ancestor exact bounds and dirty CPU oracle; 1/17/512 leaves, W1/W8, world-specific node/leaf maps, partial/inactive and curved updates"
    )
