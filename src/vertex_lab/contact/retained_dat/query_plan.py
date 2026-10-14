"""Immutable query IDs and disjoint subtree ranges; built with scene topology."""

import numpy as np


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
