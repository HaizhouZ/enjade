"""Immutable feature numbering; physical keys never contain query IDs."""

import numpy as np


def topology(n, triangles, edges):
    triangles = np.asarray(triangles, np.int32).reshape(-1, 3)
    edges = np.asarray(edges, np.int32).reshape(-1, 4)
    edge_ids = {tuple(sorted(map(int, row[2:]))): i for i, row in enumerate(edges)}
    if len(edge_ids) != len(edges):
        raise ValueError("Collision edge features must be unique")
    triangle_edges = np.empty((len(triangles), 3), np.int32)
    for t, vertices in enumerate(triangles):
        if vertices[0] == vertices[1] == vertices[2]:
            # Analytic broadphase proxy, never a mesh face feature.
            triangle_edges[t] = -1
            continue
        for h in range(3):
            pair = tuple(
                sorted((int(vertices[(h + 1) % 3]), int(vertices[(h + 2) % 3])))
            )
            if pair not in edge_ids:
                raise ValueError(
                    f"Triangle edge {pair} is missing from collision topology"
                )
            triangle_edges[t, h] = n + edge_ids[pair]
    # Shape features follow faces. Signed int32 storage, with nonnegative IDs.
    if n + len(edges) + len(triangles) >= 2**31:
        raise ValueError("Contact feature IDs exceed int32")
    return np.r_[
        np.int32(n),
        np.int32(n + len(edges)),
        np.int32(n + len(edges) + len(triangles)),
        triangle_edges.ravel(),
    ]
