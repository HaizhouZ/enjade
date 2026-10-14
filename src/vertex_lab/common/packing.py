# ruff: noqa: E741
"""Compact, device-counted input layout. Capacities are not work counts."""

import numpy as np

INT = {
    "particle_flags": 4,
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
    from vertex_lab.model.preparation import incidence as build

    return build(rows, n)


def pack(a, *, tet_state=True):
    from vertex_lab.common import runtime as gpu
    from vertex_lab.common import preparation as device
    from vertex_lab.model.preparation import concatenate, operation, tensor

    a = dict(a)
    n = len(a["reference"])
    a.setdefault("length_scale", 1.0)
    a.setdefault("contact_component", gpu.empty(0, dtype=gpu.int32))
    a.setdefault("contact_area", gpu.ones(1))
    for name, width, enabled in (
        ("tri", 3, True),
        ("edge", 2, True),
        ("tet", 19, tet_state),
    ):
        a[
            "prior_"
            + {"tri": "tri_metric", "edge": "edge_angle", "tet": "tet_state"}[name]
        ] = gpu.zeros((len(a[name + "_indices"]) if enabled else 0, width))
    for name in ("tri", "tet", "edge", "contact"):
        key = name + ("_ids" if name == "contact" else "_indices")
        a[name + "_offsets"], a[name + "_inc"] = incidence(a[key], n)
    tri = tensor(a.get("surface_tri_indices", a["tri_indices"]), gpu.int32)
    edge = tensor(a.get("surface_edge_indices", a["edge_indices"]), gpu.int32)
    mask, dat_mask = gpu.empty(n, dtype=gpu.int32), gpu.empty(n, dtype=gpu.int32)
    explicit = tensor(
        a.get("collision_vertex_mask", gpu.ones(n, dtype=gpu.int32)), gpu.int32
    )
    soft = a.get("_soft", n)
    inputs = (
        tensor(a["tet_indices"], gpu.int32),
        tri,
        edge,
        tensor(a["dat_candidates"], gpu.int32),
        explicit,
        mask,
        dat_mask,
        soft,
    )
    for phase in range(4):
        operation("pack_membership")(*inputs, phase)
    a["collision_vertex_mask"], a["dat_mask"] = mask, dat_mask
    metadata = gpu.zeros(4, dtype=gpu.int32)
    vertices = gpu.empty(n, dtype=gpu.int32)
    dat_vertices = gpu.zeros(n, dtype=gpu.int32)
    operation("pack_vertices")(mask, device.scan(mask), vertices, metadata, 0)
    operation("pack_vertices")(
        dat_mask, device.scan(dat_mask), dat_vertices, metadata, 1
    )
    counts = metadata.numpy().tolist()
    a["dat_vertices"] = dat_vertices
    header = np.zeros(65, dtype=np.int32)
    header[57] = int(a.get("contact_area_enabled", False))
    header[24] = counts[1]
    header[:4] = [n, 0, len(a["dat_candidates"]), len(a["contact_ids"])]
    ints, floats = [], []
    ni, nf = 65, 0
    for key, index in INT.items():
        arr = tensor(a[key], gpu.int32).view(-1)
        header[index] = ni
        ints.append(arr)
        ni += len(arr)
    for key, index, old in (
        ("surface_tri_indices", 26, "tri_indices"),
        ("surface_edge_indices", 27, "edge_indices"),
    ):
        header[index] = header[INT[old]]
        if key in a:
            arr = tensor(a[key], gpu.int32).view(-1)
            header[index] = ni
            ints.append(arr)
            ni += len(arr)
    if "vertex_body" in a:
        header[28], header[29], header[30] = ni, a["_bodies"], soft
        owner = tensor(a["vertex_body"], gpu.int32)
        ints.append(owner)
        ni += len(owner)
    for key, index in (
        ("body_collision_filter", 31),
        ("collision_vertex_mask", 58),
        ("dat_group", 59),
    ):
        if key in a:
            arr = tensor(a[key], gpu.int32).view(-1)
            header[index] = ni
            ints.append(arr)
            ni += len(arr)
    header[60], header[61] = ni, counts[0]
    ints.append(vertices[: counts[0]])
    ni += counts[0]
    features = topology(n, tri, edge)
    header[64] = ni
    ints.append(features)
    for key, index in FLOAT.items():
        arr = tensor(a[key], gpu.float32).view(-1)
        header[index] = nf
        floats.append(arr)
        nf += len(arr)
    integers = concatenate([tensor(header, gpu.int32), *ints])
    integers.header = header
    return integers, concatenate(floats)


def topology(n, triangles, edges):
    from vertex_lab.common import runtime as gpu
    from vertex_lab.common import preparation as device
    from vertex_lab.model.preparation import operation, tensor

    triangles, edges = tensor(triangles, gpu.int32), tensor(edges, gpu.int32)
    if n + len(edges) + len(triangles) >= 2**31:
        raise ValueError("Contact feature IDs exceed int32")
    keys = gpu.empty((len(edges), 2), dtype=gpu.uint32)
    features = gpu.empty(3 + 3 * len(triangles), dtype=gpu.int32)
    error = gpu.zeros(1, dtype=gpu.int32)
    if len(edges):
        operation("topology", "keys")(
            edges,
            triangles,
            keys,
            gpu.empty(len(edges), dtype=gpu.int32),
            features,
            error,
            n,
        )
    operation("topology", "features")(
        edges, triangles, keys, device.order(keys), features, error, n
    )
    status = int(error.numpy()[0])
    if status & 1:
        raise ValueError("Collision edge features must be unique")
    if status & 2:
        raise ValueError("Triangle edge is missing from collision topology")
    return features


def reorder_model(source, mode):
    n = len(source.rest)
    if mode == "original":
        from vertex_lab.model.preparation import arange

        order = arange(n)
        return source, order, order.clone()
    if source.bodies:
        raise ValueError("Rigid bodies currently require original vertex ordering")
    if mode != "color_spatial":
        raise ValueError("Unknown physical vertex ordering")
    from vertex_lab.model.preparation import reorder_model as prepare

    return prepare(source)


def snapshot_storages(tensors):
    """Preserve aliases/strides by restoring raw bytes into their original storage."""
    saved = []
    seen = set()
    for tensor in tensors:
        storage = tensor.allocation
        key = (storage.device, storage.data_ptr())
        if key in seen or not storage.numel():
            continue
        seen.add(key)
        saved.append((storage, storage.clone()))
    return saved
