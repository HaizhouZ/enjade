from dataclasses import dataclass
from typing import Any


@dataclass
class QueryModel:
    rest: Any
    collision_triangles: Any
    collision_edges: Any
    collision_vertex_mask: Any


@dataclass
class QueryWorld:
    model: Any
    storage_order: Any


"""Topology plan equals original disjoint subtree walks, including early leaves."""


import numpy as np
from preparation_oracle import build_query_plan, build_tree, query_order

for count in (0, 1, 2, 3, 5, 8, 17, 129):
    rng = np.random.default_rng(count)
    rest = rng.normal(size=(count * 3, 3))
    tree, _ = build_tree(rest, np.arange(count * 3).reshape(-1, 3))
    ids = tree[tree[:, 3] >= 0, 3]
    for lanes in (1, 2, 8):
        plan = build_query_plan(tree, ids, lanes)
        np.testing.assert_array_equal(plan[:count, 0], ids)
        leaves = []
        for start, stop in plan[count:]:
            assert 0 <= start <= stop <= len(tree)
            leaves.extend(int(row[3]) for row in tree[start:stop] if row[3] >= 0)
        assert sorted(leaves) == list(range(count)), (count, lanes, leaves)

    plan = build_query_plan(tree, ids, 2, symmetric=True)
    pairs = []
    for query, (edge, after_leaf) in enumerate(plan[:count]):
        assert tree[after_leaf - 1, 3] == edge
        for start, stop in plan[count:]:
            pairs.extend(
                (int(edge), int(row[3]))
                for row in tree[max(start, after_leaf) : stop]
                if row[3] >= 0
            )
    expected = {(int(a), int(b)) for i, a in enumerate(ids) for b in ids[i + 1 :]}
    assert len(pairs) == len(expected) and set(pairs) == expected

print(
    "PASS disjoint plans and unique unordered pairs: empty, singleton, unbalanced and larger trees"
)

# Query order is derived from this tree, not an independent spatial permutation.

rest = np.array(
    [[0, 0, 0], [1, 0, 0], [0, 1, 0], [9, 0, 0], [10, 0, 0], [9, 1, 0], [4, 4, 4]],
    np.float32,
)
triangles = np.array([[3, 4, 5], [0, 1, 2]], np.int32)
edges = np.array([[0, 0, 3, 4], [0, 0, 0, 1]], np.int32)
model = QueryModel(
    rest=rest,
    collision_triangles=triangles,
    collision_edges=edges,
    collision_vertex_mask=np.ones(7, np.int32),
)
order = np.array([5, 0, 6, 1, 4, 2, 3], np.int32)
world = QueryWorld(model=model, storage_order=order)
tri_tree, _ = build_tree(rest, triangles)
edge_tree, _ = build_tree(rest, edges[:, 2:])
vt = query_order(world, 0, tri_tree)
np.testing.assert_array_equal(order[vt], [0, 1, 2, 5, 4, 3, 6])
np.testing.assert_array_equal(query_order(world, 1, edge_tree), [1, 0])
assert len(set(vt)) == 7
print("PASS leaf-consistent query identities, remapped vertices and isolated particles")
