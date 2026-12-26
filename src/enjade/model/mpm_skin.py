"""Event-time remeshing of closed material contact surfaces."""

import numpy as np

from enjade.common.runtime import host_array
from enjade.model.cut_geometry import split
from enjade.model.mesh import tensor
from enjade.model.topology_change import VertexTransfer
from enjade.model.opening import (
    OpeningConflict,
    check_mesh_opening,
    plane_translation,
    support_planes,
)


def _planar_cap(poly, normal, ring, center, index):
    """Triangulate a star-shaped section without concentrating every edge at one pole."""
    from scipy.spatial import Delaunay, QhullError

    axis = np.eye(3)[np.argmin(abs(normal))]
    u = np.cross(normal, axis)
    u /= np.linalg.norm(u)
    xy = (poly - center) @ np.stack((u, np.cross(normal, u)), axis=1)
    points = np.vstack((xy, np.zeros(2)))
    try:
        mesh = Delaunay(points)
    except QhullError as exc:
        raise ValueError("Unable to triangulate the cut surface") from exc
    count = len(ring)
    # Keep the interior connected to the pole without crossing any boundary
    # edge. Qhull may add triangles beyond a nearly collinear boundary.
    queue = [int(mesh.vertex_to_simplex[count])]
    seen = set()
    boundary = set()
    while queue:
        face = queue.pop()
        if face in seen:
            continue
        seen.add(face)
        tri = mesh.simplices[face]
        for k, neighbor in enumerate(mesh.neighbors[face]):
            a, b = tri[(k + 1) % 3], tri[(k + 2) % 3]
            if max(a, b) < count and abs(a - b) in (1, count - 1):
                boundary.add(min(a, b) if abs(a - b) == 1 else count - 1)
            elif neighbor >= 0:
                queue.append(int(neighbor))
    if len(boundary) != count or len(seen) != count:
        # A concave constraint is missing. The caller already verified
        # visibility from the pole, so the original fan is a valid covering.
        return [(v, u, index) for u, v in zip(ring, np.roll(ring, -1))]
    rows = mesh.simplices[sorted(seen)]
    if np.linalg.det(xy[:2]) > 0:
        rows = rows[:, ::-1]
    return np.asarray([*ring, index])[rows].tolist()


def _cap(points, triangles, normal, tip=None):
    """Close the oriented boundary loops of a split, manifold MPM skin."""
    boundary = set()
    for tri in triangles:
        for a, b in zip(tri, np.roll(tri, -1)):
            if (b, a) in boundary:
                boundary.remove((b, a))
            else:
                boundary.add((a, b))
    successor = dict(boundary)
    if len(successor) != len(boundary):
        raise ValueError("Nonmanifold cut contour")
    faces = triangles.tolist()
    vertices = points.tolist()
    loops = []
    while successor:
        a, b = successor.popitem()
        ring = [a]
        while b != a:
            ring.append(b)
            b = successor.pop(b)
        poly = points[ring]
        # A local tear has both banks of the crack on the same loop.
        # Connect them to the prescribed interior blade tip. A through
        # cut has a separate, planar loop on each fragment.
        local = tip is not None and np.ptp(poly @ normal) > 1e-6
        center = tip if local else poly[0] + (poly - poly[0]).mean(0)
        edges = poly - center
        normals = np.cross(edges, np.roll(edges, -1, axis=0))
        if np.any(np.linalg.norm(normals, axis=1) < 1e-11):
            raise ValueError("Degenerate cut cap. Place the blade tip inside the body.")
        signs = normals @ normal
        if not local and not (np.all(signs > 0) or np.all(signs < 0)):
            raise ValueError("Cut contour must be star shaped about its mean")
        if local:
            faces.extend((v, u, len(vertices)) for u, v in zip(ring, np.roll(ring, -1)))
        else:
            faces.extend(_planar_cap(poly, normal, ring, center, len(vertices)))
        loops.append(ring)
        vertices.append(center.tolist())
    return np.asarray(vertices), np.asarray(faces), loops


def _coarsen_skin(points, triangles, labels, radius, edited, loaded):
    """Remove unresolved edges only when the material surface is unchanged."""
    if not radius:
        return points, triangles, labels, np.arange(len(points))
    # An intersection next to an old vertex can create two disjoint
    # contact features within the solver's radius on a flat sheet.
    xyz = points.astype(float)
    faces = triangles.copy()
    active = np.ones(len(faces), bool)
    incident = [set() for _ in points]
    for i, row in enumerate(faces):
        for v in row:
            incident[v].add(i)
    tol = np.finfo(np.float32).eps * np.abs(xyz).max()

    def contract(a, b):
        if loaded[a]:
            return False
        shared = incident[a] & incident[b]
        if len(shared) != 2:
            return False
        ia = list(incident[a])
        adjacent = set(faces[ia].ravel()) & set(faces[list(incident[b])].ravel())
        if len(adjacent) != 4 or len(incident[a] | incident[b]) < 5:
            return False
        # The surviving vertex must lie in every incident plane. This
        # permits sliding along a crease, never across one or off a corner.
        old = xyz[faces[ia]]
        normal = np.cross(old[:, 1] - old[:, 0], old[:, 2] - old[:, 0])
        if np.any(
            np.abs(normal @ (xyz[b] - xyz[a])) > tol * np.linalg.norm(normal, axis=1)
        ):
            return False
        keep = list(incident[a] - shared)
        changed = faces[keep].copy()
        changed[changed == a] = b
        old = xyz[faces[keep]]
        new = xyz[changed]

        def normals(v):
            return np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0])

        if np.any((normals(old) * normals(new)).sum(1) <= 0):
            return False
        for i in shared:
            active[i] = False
            for v in faces[i]:
                incident[v].remove(i)
        faces[keep] = changed
        incident[b].update(keep)
        incident[a].clear()
        return True

    while True:
        ids = np.flatnonzero(active)
        live = faces[ids]
        other = np.roll(live, 1, axis=1)
        length = np.linalg.norm(xyz[live] - xyz[other], axis=2)
        y = xyz[live]
        altitude = np.linalg.norm(
            np.cross(y[:, 1] - y[:, 0], y[:, 2] - y[:, 0]), axis=1
        ) / length.max(1)
        rows = np.flatnonzero((altitude < radius) & edited[live[:, 0]])
        changed = False
        for i in rows[np.argsort(altitude[rows])]:
            if not active[ids[i]] or not np.array_equal(live[i], faces[ids[i]]):
                continue
            for k in np.argsort(length[i]):
                a, b = live[i, k], other[i, k]
                if contract(a, b) or contract(b, a):
                    changed = True
                    break
        if not changed:
            break
    ids, inverse = np.unique(live, return_inverse=True)
    return points[ids], inverse.reshape(live.shape), labels[ids], ids


def material_neighbors(m, points, width=16):
    """Bind each skin point to its own velocity field. -1 ends a short row."""
    from scipy.spatial import cKDTree

    x = m.x.numpy()
    width = min(width, len(x))
    if m.skin_labels is None:
        if m.fragment_count > 1:
            raise ValueError("Missing MPM skin ownership")
        ids = cKDTree(x).query(points, k=width)[1]
        return np.asarray(ids, np.int32).reshape(len(points), width)

    fields = m.labels.numpy()
    skin = m.skin_labels.numpy()
    ids = np.full((len(points), width), -1, np.int32)
    for field in np.unique(skin):
        particles = np.flatnonzero(fields == field)
        if not len(particles):
            raise ValueError("MPM skin field has no material particles")
        rows = np.flatnonzero(skin == field)
        k = min(width, len(particles))
        local = cKDTree(x[particles]).query(points[rows], k=k)[1]
        ids[rows, :k] = particles[local].reshape(len(rows), k)
    return ids


def skin_mesh(model):
    """Read the particle-owned prefix of a mixed surface in local indices."""
    m = model.mpm
    faces = host_array(model.surface_triangles)
    faces = faces[faces[:, 0] < m.fem_offset] - m.nodes
    labels = None if m.skin_labels is None else m.skin_labels.numpy()
    return m.embedding_state.positions.numpy(), faces, labels


def prolong(values, splits):
    """Append edge midpoints in dependency order, allocating only once."""
    if not splits:
        return values
    n = len(values)
    result = np.empty((n + sum(map(len, splits)), *values.shape[1:]), values.dtype)
    result[:n] = values
    for edges in splits:
        result[n:n + len(edges)] = result[:n][edges].mean(1)
        n += len(edges)
    return result


def refine_skin(points, triangles, labels, spacing, splits=None):
    """Bisect overlong edges on both incident faces, preserving winding.

    A long radial edge of a new cap must not force global four-way
    subdivision of an already resolved skin. Use the float32 positions
    that the device validates. Model.add_mpm still checks the full result.
    """
    points = points.astype(np.float32)
    if not np.isfinite(points).all():
        raise ValueError("Nonfinite MPM skin")
    while True:
        a, b = triangles, np.roll(triangles, -1, axis=1)
        delta = points[a] - points[b]
        length = np.einsum("ijk,ijk->ij", delta, delta)
        split = length > np.float32(spacing) ** 2
        if not split.any():
            return points, triangles, labels
        edges, inverse = np.unique(
            np.sort(np.column_stack((a[split], b[split])), axis=1),
            axis=0,
            return_inverse=True,
        )
        if splits is not None:
            splits.append(edges)
        nodes = np.full_like(triangles, -1)
        nodes[split] = len(points) + inverse.ravel()
        midpoints = points[edges].mean(1)
        if np.any(np.all(points[edges] == midpoints[:, None], axis=2)):
            raise ValueError("MPM skin refinement exceeds coordinate precision")
        points = np.vstack((points, midpoints))
        if labels is not None:
            labels = np.r_[labels, labels[edges[:, 0]]]
        # Rotate the longest edge to (a,b). Each of the other two
        # edges belongs to exactly one of the two children.
        rows = [triangles[~split.any(1)]]
        active = np.flatnonzero(split.any(1))
        order = (length[active].argmax(1)[:, None] + np.arange(3)) % 3
        a, b, c = triangles[active[:, None], order].T
        ab, bc, ca = nodes[active[:, None], order].T
        for u, v, mid in ((b, c, bc), (c, a, ca)):
            marked = mid >= 0
            rows.append(np.column_stack((u, v, ab))[~marked])
            rows.append(np.column_stack((u, mid, ab))[marked])
            rows.append(np.column_stack((mid, v, ab))[marked])
        triangles = np.vstack(rows)


def _finish_skin(world, surface, vertices, triangles, labels, mapping, loops, edited):
    """Track sample ancestry through opening, coarsening and bisection."""
    from enjade.model.momentum import point_loads

    m = world.model.mpm
    src = slice(m.nodes, m.fem_offset)
    a, b = mapping.ends.T
    source = np.r_[np.where(a == b, a, -1), np.full(len(loops), -1, int)]
    force = world.force[src].numpy()
    if edited is not None:
        loaded = (source >= 0) & np.any(force[source] != 0, axis=1)
        vertices, triangles, labels, keep = _coarsen_skin(
            vertices,
            triangles,
            labels,
            world.model.contact.radius,
            edited,
            loaded,
        )
        source = source[keep]
    else:
        keep = np.arange(len(source))
    splits = []
    vertices, triangles, labels = refine_skin(
        vertices, triangles, labels, m.settings.spacing, splits
    )
    source = np.pad(source, (0, len(vertices) - len(source)), constant_values=-1)
    # The MPM proxy uses a uniform lump for every sample. A duplicated
    # material node shares its old point load between the two banks.
    load = point_loads(source, np.ones(len(source)), force)
    changed = np.flatnonzero(
        (source >= 0) & np.any(vertices != surface[source], axis=1)
    )

    def extend(values):
        base = mapping.interpolate(values)
        centers = np.asarray([base[ring].mean(0) for ring in loops]).reshape(-1, 3)
        return prolong(np.vstack((base, centers))[keep], splits)

    state = VertexTransfer(
        np.where(source >= 0, source + m.nodes, -1),
        changed,
        target=vertices + extend(world.target[src].numpy() - surface),
        velocity=extend(world.velocity[src].numpy()),
        force=load,
    )
    return (
        vertices,
        triangles,
        None if labels is None else tensor(labels, "int32"),
        state,
    )


def split_skin(world, p, n, radius, skin_shifts, fields, gap):
    """Remesh only the MPM surface and follow material ancestry at the seam."""
    model = world.model
    m = model.mpm
    surface, faces, old = skin_mesh(model)
    surface = surface.astype(float)
    result = split(surface, faces, p, n, radius, 0.0)
    if result is None:
        return None
    mapping, tri, _, lip = result
    start = mapping.interpolate(surface)
    distance = (start - p) @ n
    side = np.where(lip != 0, lip, np.sign(distance))
    if old is None:
        old = np.zeros(len(surface), int)
    parents = old[mapping.ends[:, 0]]
    hit = np.linalg.norm(start - p - distance[:, None] * n, axis=1) <= radius
    offset = np.zeros_like(start)
    if fields is not None:
        # A field split is a through cut. Require both representations to
        # agree, including uncut parents in a second or later operation.
        keys = 2 * parents + (side > 0)
        labels = np.searchsorted(fields, keys)
        if not np.array_equal(np.unique(keys), fields) or np.any(
            labels[tri] != labels[tri[:, :1]]
        ):
            raise ValueError("Cut must assign a closed skin to each fragment")
        hit = np.bincount(fields // 2, minlength=m.fields)[parents] > 1
    elif m.fields > 1:
        raise ValueError("A multifield skin requires a through cut")
    if skin_shifts is not None:
        offset[hit] = (gap / 2) * side[hit, None] * n + skin_shifts[parents[hit]]
    vertices, triangles, loops = _cap(
        start + offset, tri, n, p if np.isfinite(radius) else None
    )
    if fields is None:
        return _finish_skin(
            world, surface, vertices, triangles, None, mapping, loops, None
        )
    centers = np.array([ring[0] for ring in loops], int)
    # Cap centers translate with their loop. They have no predecessor in
    # the mesh, but must participate in VT and EE opening checks too.
    moving_parents = np.unique(parents[hit])
    parents = np.r_[parents, parents[centers]]
    labels = np.r_[labels, labels[centers]]
    offset = np.vstack((offset, offset[centers]))
    start = np.vstack((start, vertices[len(start) :] - offset[len(start) :]))
    # Centers are new features, distinct from the vertices of their loops.
    center_ids = len(surface) + np.arange(len(centers))
    ends = np.vstack((mapping.ends, np.column_stack((center_ids, center_ids))))
    planes = support_planes(model)
    if planes is not None:
        for parent in moving_parents:
            mask = parents == parent
            correction = plane_translation(
                planes, start[mask], offset[mask], np.zeros(mask.sum())
            )
            if np.linalg.norm(correction) > 1e-9:
                raise OpeningConflict("MPM skin opening violates support clearance")
    check_mesh_opening(
        model,
        world.positions(),
        start,
        offset,
        triangles,
        np.zeros(len(start)),
        parents,
        ends,
        n,
        replaced=(m.nodes, m.fem_offset),
    )
    return _finish_skin(
        world,
        surface,
        vertices,
        triangles,
        labels,
        mapping,
        loops,
        np.isin(parents, moving_parents),
    )
