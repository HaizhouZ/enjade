# SPDX-License-Identifier: Apache-2.0
# ruff: noqa: E741
"""Immutable spatial ordering, BVH topology and disjoint query plans."""

import numpy as np


def query_order(world, kind, tree=None):
    """Execution IDs matching the queried tree, without changing physical IDs."""
    model = world.model
    if kind == 0:
        ids = np.flatnonzero(model.collision_vertex_mask[world.storage_order]).astype(
            np.int32
        )
        centers = model.rest[world.storage_order[ids]]
    else:
        ids = np.arange(len(model.collision_edges), dtype=np.int32)
        centers = model.rest[model.collision_edges[:, 2:]].mean(axis=1)
    if tree is None:
        return morton_order(centers, ids)
    leaves = np.asarray(tree)[np.asarray(tree)[:, 3] >= 0, 3]
    if kind == 1:
        return leaves.copy()
    # A vertex can belong to several leaves: assign one stable owner solely
    # for scheduling. Keep isolated collision particles rather than dropping them.
    ranks = np.full(len(model.rest), len(leaves), dtype=np.int32)
    for rank, primitive in enumerate(leaves):
        vertices = model.collision_triangles[primitive]
        ranks[vertices] = np.minimum(ranks[vertices], rank)
    order = morton_order(centers, ids)
    connected = ranks[world.storage_order[ids]] < len(leaves)
    incident = ids[connected]
    incident = incident[np.lexsort((incident, ranks[world.storage_order[incident]]))]
    isolated = order[ranks[world.storage_order[order]] == len(leaves)]
    return np.concatenate((incident, isolated))


def morton_order(points, ids=None):
    """Return IDs ordered by 63-bit Morton code, then by stable physical ID.

    Scene preparation only. Use vectorized bit dilation (not per-point Python
    loops); a common axis scale preserves the geometry's aspect ratio. Float64
    subtraction avoids overflowing finite FP32 coordinate ranges. Quantization
    affects execution order only and never collision bounds or predicates.
    """
    points = np.asarray(points, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all():
        raise ValueError("Morton points must be a finite (n, 3) array")
    ids = np.arange(len(points), dtype=np.int32) if ids is None else np.asarray(ids)
    if ids.shape != (len(points),) or ids.dtype.kind not in "iu":
        raise ValueError("Morton IDs must be one integer per point")
    if len(points) < 2:
        return ids.copy()
    relative = points - points.min(axis=0)
    extent = relative.max()
    quantized = (
        np.zeros(points.shape, dtype=np.uint64)
        if extent == 0
        else np.floor((relative / extent) * ((1 << 21) - 1)).astype(np.uint64)
    )
    # Spread the 21 bits of each axis into every third bit of a uint64.
    x = quantized
    for shift, mask in (
        (32, 0x1F00000000FFFF),
        (16, 0x1F0000FF0000FF),
        (8, 0x100F00F00F00F00F),
        (4, 0x10C30C30C30C30C3),
        (2, 0x1249249249249249),
    ):
        x = (x | (x << np.uint64(shift))) & np.uint64(mask)
    keys = x[:, 0] | (x[:, 1] << np.uint64(1)) | (x[:, 2] << np.uint64(2))
    return ids[np.lexsort((ids, keys))].copy()


def build_tree(rest, primitives):
    """Preorder nodes [left, right, escape, primitive]; level IDs for GPU refit."""
    centers = rest[primitives].mean(axis=1) if len(primitives) else np.empty((0, 3))
    nodes, levels = [], []

    def build(ids, depth):
        node = len(nodes)
        nodes.append([-1, -1, -1, -1])
        if depth == len(levels):
            levels.append([])
        levels[depth].append(node)
        if len(ids) == 1:
            nodes[node][3] = int(ids[0])
        else:
            axis = int(np.ptp(centers[ids], axis=0).argmax())
            order = ids[np.argsort(centers[ids, axis], kind="stable")]
            mid = len(order) // 2
            nodes[node][0] = build(order[:mid], depth + 1)
            nodes[node][1] = build(order[mid:], depth + 1)
        nodes[node][2] = len(nodes)
        return node

    if len(primitives):
        build(np.arange(len(primitives)), 0)
    else:
        nodes = [[-1, -1, 1, -1]]
    internal = [[i for i in row if nodes[i][3] < 0] for row in levels]
    leaves = [i for i, row in enumerate(nodes) if row[3] >= 0]
    return np.asarray(nodes, np.int32), [np.asarray(leaves, np.int32)] + [
        np.asarray(row, np.int32) for row in reversed(internal) if row
    ]


def build_query_plan(tree, query_ids, lanes, *, symmetric=False):
    """Resolve topology-only walks once; bounds and dirty tests remain dynamic."""
    if lanes < 1 or lanes & (lanes - 1):
        raise ValueError("Query subdivision must be a positive power of two")
    tree = np.asarray(tree, dtype=np.int32)
    query_ids = np.asarray(query_ids, dtype=np.int32)
    count, nodes = len(query_ids), len(tree)
    result = np.zeros((count + lanes, 2), dtype=np.int32)
    result[:count, 0] = query_ids
    if symmetric:
        leaf_nodes = np.flatnonzero(tree[:, 3] >= 0)
        lookup = np.empty(len(leaf_nodes), dtype=np.int32)
        lookup[tree[leaf_nodes, 3]] = leaf_nodes
        result[:count, 1] = lookup[query_ids] + 1
    for lane in range(lanes):
        node = 0
        for level in range(lanes.bit_length() - 1):
            branch = (lane >> (lanes.bit_length() - 2 - level)) & 1
            if node < nodes:
                if tree[node, 3] < 0:
                    child = int(tree[node, branch])
                    node = child if child >= 0 else nodes
                elif branch:
                    node = nodes
        result[count + lane] = (node, tree[node, 2] if node < nodes else nodes)
    return result
