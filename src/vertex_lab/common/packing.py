# ruff: noqa: E741
"""Compact, device-counted input layout. Capacities are not work counts."""

import numpy as np
import torch


INT = {
    "particle_flags": 4,
    "particle_colors": 5,
    "color_offsets": 6,
    "color_ids": 7,
    "tri_indices": 8,
    "tet_indices": 9,
    "edge_indices": 10,
    "tri_offsets": 11,
    "tri_inc": 12,
    "tet_offsets": 13,
    "tet_inc": 14,
    "edge_offsets": 15,
    "edge_inc": 16,
    "contact_ids": 17,
    "contact_offsets": 18,
    "contact_inc": 19,
    "dat_candidates": 20,
    "update_offsets": 21,
    "update_ids": 22,
    "dat_vertices": 23,
    "dat_mask": 25,
    "contact_component": 56,
}


FLOAT = {
    "particle_mass": 32,
    "old_q": 33,
    "inertia": 34,
    "reference": 35,
    "tri_poses": 36,
    "tri_materials": 37,
    "tri_areas": 38,
    "tet_poses": 39,
    "tet_materials": 40,
    "edge_bending_properties": 41,
    "edge_rest_angle": 42,
    "edge_rest_length": 43,
    "contact_weights": 44,
    "contact_normals": 45,
    "contact_params": 46,
    "contact_slip_offset": 47,
    "dt": 48,
    "dat_eps": 49,
    "dat_gamma": 50,
    "prior_tri_metric": 51,
    "prior_edge_angle": 52,
    "prior_tet_state": 53,
    "length_scale": 54,
    "contact_area": 55,
}


def incidence(rows, n):
    v = rows.ravel()
    encoded = np.arange(v.size, dtype=np.int32)
    valid = v >= 0
    v = v[valid]
    encoded = encoded[valid]
    order = np.argsort(v, kind="stable")
    counts = np.bincount(v, minlength=n)
    return np.r_[0, np.cumsum(counts)].astype(np.int32), encoded[order]


def pack(a, *, tet_state=True):
    a = dict(a)
    a.setdefault("length_scale", np.float32(1.0))
    n = len(a["reference"])
    a.setdefault("contact_component", np.empty(0, np.int32))
    a.setdefault("contact_area", np.ones(1, np.float32))
    # Derived per-substep state, never loaded from a captured fixture.
    a["prior_tri_metric"] = np.zeros((len(a["tri_indices"]), 3), np.float32)
    a["prior_edge_angle"] = np.zeros((len(a["edge_indices"]), 2), np.float32)
    a["prior_tet_state"] = np.zeros(
        (len(a["tet_indices"]) if tet_state else 0, 19), np.float32
    )
    colors = a["particle_colors"]
    nc = int(colors.max()) + 1
    a["color_ids"] = np.argsort(colors, kind="stable").astype(np.int32)
    a["color_offsets"] = np.r_[0, np.cumsum(np.bincount(colors, minlength=nc))].astype(
        np.int32
    )
    for name, key in [
        ("tri", "tri_indices"),
        ("tet", "tet_indices"),
        ("edge", "edge_indices"),
        ("contact", "contact_ids"),
    ]:
        a[name + "_offsets"], a[name + "_inc"] = incidence(a[key], n)
    a["dat_vertices"] = np.unique(a["dat_candidates"][:, 1:]).astype(np.int32)
    a["dat_mask"] = np.zeros(n, dtype=np.int32)
    a["dat_mask"][a["dat_vertices"]] = 1
    updates = [
        np.union1d(a["dat_vertices"], np.flatnonzero(colors == c)).astype(np.int32)
        for c in range(nc)
    ]
    a["update_ids"] = np.concatenate(updates)
    a["update_offsets"] = np.r_[0, np.cumsum([len(v) for v in updates])].astype(
        np.int32
    )
    header = np.zeros(65, dtype=np.int32)
    header[57] = int(a.get("contact_area_enabled", False))
    header[24] = len(a["dat_vertices"])
    # Reserve room for GPU rebuilds when candidate membership changes.
    a["dat_vertices"] = np.pad(a["dat_vertices"], (0, n - len(a["dat_vertices"])))
    header[:4] = [n, nc, len(a["dat_candidates"]), len(a["contact_ids"])]
    ints = [header]
    floats = []
    ni = 65
    nf = 0
    for key, index in INT.items():
        arr = np.asarray(a[key], dtype=np.int32).ravel()
        header[index] = ni
        ints.append(arr)
        ni += len(arr)
    # Geometry aliases preserve the old allocation/offsets for soft-only models.
    for key, index, old in (
        ("surface_tri_indices", 26, "tri_indices"),
        ("surface_edge_indices", 27, "edge_indices"),
    ):
        header[index] = header[INT[old]]
        if key in a:
            arr = np.asarray(a[key], np.int32).ravel()
            header[index] = ni
            ints.append(arr)
            ni += len(arr)
    if "vertex_body" in a:
        header[28] = ni
        owner = np.asarray(a["vertex_body"], np.int32)
        ints.append(owner)
        ni += len(owner)
        header[29] = int(owner.max()) + 1
        header[30] = int(np.sum(owner < 0))
    if "body_collision_filter" in a:
        header[31] = ni
        arr = np.asarray(a["body_collision_filter"], np.int32).ravel()
        ints.append(arr)
        ni += len(arr)
    for key, index in (("collision_vertex_mask", 58), ("dat_group", 59)):
        if key in a:
            arr = np.asarray(a[key], np.int32).reshape(n)
            header[index] = ni
            ints.append(arr)
            ni += len(arr)
    vertices = np.flatnonzero(a.get("collision_vertex_mask", np.ones(n))).astype(
        np.int32
    )
    header[60], header[61] = ni, len(vertices)
    ints.append(vertices)
    ni += len(vertices)
    features = topology(n, a.get("surface_tri_indices", a["tri_indices"]),
                        a.get("surface_edge_indices", a["edge_indices"]))
    header[64] = ni
    ints.append(features)
    ni += len(features)
    for key, index in FLOAT.items():
        arr = np.asarray(a[key], dtype=np.float32).ravel()
        header[index] = nf
        floats.append(arr)
        nf += len(arr)
    return np.concatenate(ints), np.concatenate(floats)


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


def snapshot_storages(tensors):
    """Preserve aliases/strides by restoring raw bytes into their original storage."""
    saved = []
    seen = set()
    for tensor in tensors:
        storage = tensor.untyped_storage()
        key = (tensor.device, storage.data_ptr(), storage.nbytes())
        if key in seen or not storage.nbytes():
            continue
        seen.add(key)
        view = torch.empty(0, dtype=torch.uint8, device=tensor.device).set_(
            storage, 0, (storage.nbytes(),), (1,)
        )
        saved.append((view, view.clone()))
    return saved
