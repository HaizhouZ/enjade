"""Per-world spatial median topology; runtime bounds and queries live on device."""

import numpy as np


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
