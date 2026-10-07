"""Construction-time physical ordering; numerical verification runs on GPU."""

import numpy as np


def reorder_model(source, mode):
    n = len(source.rest)
    if mode == "original":
        order = np.arange(n, dtype=np.int32)
        return source, order, order.copy()
    if source.bodies:
        raise ValueError("Rigid bodies currently require original vertex ordering")
    if mode != "color_spatial":
        raise ValueError("Unknown physical vertex ordering")
    parent = np.arange(n)

    def root(v):
        while parent[v] != v:
            parent[v] = parent[parent[v]]
            v = parent[v]
        return v

    fields = ("tri_indices", "tet_indices", "edge_indices")
    for key in fields:
        for row in source.data[key]:
            valid = row[row >= 0]
            for v in valid[1:]:
                parent[root(int(v))] = root(int(valid[0]))
    body = np.array([root(v) for v in range(n)])
    x = source.rest.astype(np.float64)
    quantized = np.floor(
        (x - x.min(0)) / np.maximum(np.ptp(x, axis=0), 1e-30) * 4095
    ).astype(np.uint64)
    morton = np.zeros(n, np.uint64)
    for bit in range(12):
        for axis in range(3):
            morton |= ((quantized[:, axis] >> bit) & 1) << (3 * bit + axis)
    order = np.lexsort(
        (np.arange(n), morton, body, source.data["particle_colors"])
    ).astype(np.int32)
    inverse = np.empty(n, np.int32)
    inverse[order] = np.arange(n, dtype=np.int32)
    model = source.clone()
    model.rest = source.rest[order].copy()
    for key in ("particle_mass", "particle_flags", "particle_colors"):
        model.data[key] = source.data[key][order].copy()
    if "collision_vertex_mask" in source.data:
        model.data["collision_vertex_mask"] = source.data["collision_vertex_mask"][
            order
        ].copy()
    if "dat_group" in source.data:
        model.data["dat_group"] = inverse[source.data["dat_group"][order]]
    for key in fields:
        ids = source.data[key]
        model.data[key] = np.where(ids >= 0, inverse[np.maximum(ids, 0)], -1)
    return model, order, inverse
