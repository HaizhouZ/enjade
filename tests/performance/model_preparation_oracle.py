"""Frozen independent CPU construction oracle; never imported by production."""

import numpy as np

from vertex_lab.model.model import array


def mesh(
    positions,
    triangles=(),
    tets=(),
    mass=0.001,
    membrane=None,
    solid=(100000.0, 0.3, 0.0),
    bending=None,
    pinned=(),
    planes=(),
    contact=None,
    name="world",
    bodies=(),
):
    q = array(positions, 3)
    tri, tet = (array(triangles, 3, np.int32), array(tets, 4, np.int32))
    if len(tet) and (not len(tri)):
        boundary = {}
        for ids in tet:
            for local in ((0, 2, 1), (0, 1, 3), (0, 3, 2), (1, 2, 3)):
                face = tuple((int(ids[i]) for i in local))
                boundary.setdefault(tuple(sorted(face)), []).append(face)
        if any((len(faces) > 2 for faces in boundary.values())):
            raise ValueError("Nonmanifold tetrahedral boundary")
        tri = array(
            [faces[0] for faces in boundary.values() if len(faces) == 1], 3, np.int32
        )
    if membrane is None:
        membrane = (0.0, 0.0, 0.0) if len(tet) else (20.0, 20.0, 0.0)
    if bending is None:
        bending = (0.0, 0.0) if len(tet) else (0.0001, 0.0)
    n = len(q)
    if any((np.any(x < 0) or np.any(x >= n) for x in (tri, tet))):
        raise ValueError("Mesh index out of range")
    poses, areas = ([], [])
    for a, b, c in tri:
        u, v = (q[b].astype(float) - q[a], q[c].astype(float) - q[a])
        length, area2 = (np.linalg.norm(u), np.linalg.norm(np.cross(u, v)))
        if area2 < 1e-12:
            raise ValueError("Degenerate rest triangle")
        dm = np.array([[length, np.dot(u, v) / length], [0, area2 / length]])
        poses.append(np.linalg.inv(dm))
        areas.append(area2 * 0.5)
    tetpose = []
    for e in tet:
        dm = (q[e[1:]].astype(float) - q[e[0]]).T
        if np.linalg.det(dm) <= 1e-12:
            raise ValueError("Tetrahedra require positive nonzero rest volume")
        tetpose.append(np.linalg.inv(dm))
    edges = {}
    for a, b, c in tri:
        for u, v, opposite in ((a, b, c), (b, c, a), (c, a, b)):
            key = tuple(sorted((int(u), int(v))))
            if key not in edges:
                edges[key] = [int(opposite), -1, int(u), int(v)]
            elif edges[key][1] == -1:
                row = edges[key]
                if (u, v) != (row[3], row[2]):
                    raise ValueError("Surface winding must be consistent")
                row[1] = int(opposite)
            else:
                raise ValueError("Nonmanifold surface edge")
    edge = array(list(edges.values()), 4, np.int32)
    angles, lengths = ([], [])
    for a, b, c, d in edge:
        ev = q[d].astype(float) - q[c]
        lengths.append(np.linalg.norm(ev))
        theta = 0.0
        if a >= 0 and b >= 0:
            n1 = np.cross(q[c] - q[a], q[d] - q[a]).astype(float)
            n2 = np.cross(q[d] - q[b], q[c] - q[b]).astype(float)
            n1 /= np.linalg.norm(n1)
            n2 /= np.linalg.norm(n2)
            theta = np.arctan2(
                np.dot(np.cross(n1, n2), ev / lengths[-1]),
                np.clip(np.dot(n1, n2), -1, 1),
            )
        angles.append(theta)
    E, nu, kd = solid
    if E < 0 or not -1 < nu < 0.5 or kd < 0:
        raise ValueError("Invalid isotropic solid coefficients")
    mu, lam = (E / (2 * (1 + nu)), E * nu / ((1 + nu) * (1 - 2 * nu)))
    flags = np.ones(n, np.int32)
    flags[np.asarray(pinned, dtype=np.int32)] = 0
    data = dict(
        particle_mass=np.broadcast_to(mass, (n,)).astype(np.float32).copy(),
        particle_flags=flags,
        tri_indices=tri,
        tri_poses=np.asarray(poses, np.float32).reshape(-1, 2, 2),
        tri_areas=np.asarray(areas, np.float32),
        tri_materials=np.tile([*membrane, 0, 0], (len(tri), 1)).astype(np.float32),
        tet_indices=tet,
        tet_poses=np.asarray(tetpose, np.float32).reshape(-1, 3, 3),
        tet_materials=np.tile([mu, lam, kd], (len(tet), 1)).astype(np.float32),
        edge_indices=edge,
        edge_rest_angle=np.asarray(angles, np.float32),
        edge_rest_length=np.asarray(lengths, np.float32),
        edge_bending_properties=np.tile(bending, (len(edge), 1)).astype(np.float32),
    )
    return (q, data)


def area_lumped_mass(q, faces, areal_density):
    """Lump one third of each rest triangle's mass to each incident vertex."""
    area = (
        np.linalg.norm(
            np.cross(q[faces[:, 1]] - q[faces[:, 0]], q[faces[:, 2]] - q[faces[:, 0]]),
            axis=1,
        )
        / 2
    )
    mass = np.zeros(len(q))
    for col in range(3):
        np.add.at(mass, faces[:, col], area * areal_density / 3)
    return mass


def map_plate_bending(model, modulus):
    """Map source plate modulus to the native length-weighted hinge law."""
    areas = {}
    for tri, area in zip(model.data["tri_indices"], model.data["tri_areas"]):
        for a, b in ((0, 1), (1, 2), (2, 0)):
            key = tuple(sorted((int(tri[a]), int(tri[b]))))
            areas[key] = areas.get(key, 0.0) + float(area)
    for index, (edge, length) in enumerate(
        zip(model.data["edge_indices"], model.data["edge_rest_length"])
    ):
        if edge[1] >= 0:
            model.data["edge_bending_properties"][index, 0] = (
                modulus * float(length) / areas[tuple(sorted(map(int, edge[2:])))]
            )


def build_contact_areas(model):
    if len(model.data["tet_indices"]):
        raise ValueError(
            "Area-weighted contact currently supports shells and rigid bodies"
        )
    if model.contact.reference_area <= 0:
        raise ValueError("A positive fixed contact reference area is required")
    n = len(model.rest)
    soft = model.soft_vertex_count
    parent = np.arange(n)

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    area = np.zeros(n, dtype=np.float64)
    for tri, measure in zip(model.data["tri_indices"], model.data["tri_areas"]):
        if np.any(tri >= soft):
            raise ValueError("Shell triangle crosses rigid ownership")
        area[tri] += float(measure) / 3
        for i in tri[1:]:
            parent[find(int(i))] = find(int(tri[0]))
    roots = [find(i) for i in range(soft)]
    _, component = np.unique(roots, return_inverse=True)
    labels = np.empty(n, np.int32)
    labels[:soft] = component
    base = int(component.max() + 1) if soft else 0
    begin = soft
    for j, body in enumerate(model.bodies):
        labels[begin : begin + len(body.points)] = base + j
        begin += len(body.points)
    if soft and np.any(area[:soft] <= 0):
        raise ValueError("Area-weighted soft vertices must belong to a shell surface")
    area[:soft] /= model.contact.reference_area
    area[soft:] = 1
    return (area.astype(np.float32), labels)


def incidence(rows, n):
    v = rows.ravel()
    encoded = np.arange(v.size, dtype=np.int32)
    valid = v >= 0
    v = v[valid]
    encoded = encoded[valid]
    order = np.argsort(v, kind="stable")
    counts = np.bincount(v, minlength=n)
    return (np.r_[0, np.cumsum(counts)].astype(np.int32), encoded[order])


def topology(n, triangles, edges):
    triangles = np.asarray(triangles, np.int32).reshape(-1, 3)
    edges = np.asarray(edges, np.int32).reshape(-1, 4)
    edge_ids = {tuple(sorted(map(int, row[2:]))): i for i, row in enumerate(edges)}
    if len(edge_ids) != len(edges):
        raise ValueError("Collision edge features must be unique")
    triangle_edges = np.empty((len(triangles), 3), np.int32)
    for t, vertices in enumerate(triangles):
        if vertices[0] == vertices[1] == vertices[2]:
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
        return (source, order, order.copy())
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
            morton |= (quantized[:, axis] >> bit & 1) << 3 * bit + axis
    order = np.lexsort((np.arange(n), morton, body)).astype(np.int32)
    inverse = np.empty(n, np.int32)
    inverse[order] = np.arange(n, dtype=np.int32)
    model = source.clone()
    model.rest = source.rest[order].copy()
    for key in ("particle_mass", "particle_flags"):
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
    return (model, order, inverse)
