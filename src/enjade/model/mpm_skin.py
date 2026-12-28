"""Collision sample ownership and transfer on material topology changes."""

import numpy as np

from enjade.common.particle_diagnostics import component_labels
from enjade.common.runtime import host_array
from enjade.model.mesh import tensor
from enjade.model.topology_change import VertexTransfer


def skin_mesh(model):
    """Read the particle-owned prefix of a mixed surface in local indices."""
    m = model.mpm
    faces = host_array(model.surface_triangles)
    span = model.material_slice("mpm")
    faces = faces[faces[:, 0] < span.stop] - span.start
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

    Refine only stretched triangles. Use the float32 positions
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


def _owners(m, faces):
    """Resolve appended midpoints by connectivity to the original vertices."""
    if len(m.skin_ranges) <= 1:
        return np.zeros(m.skin_count, int)
    tri = faces - m.point_count
    groups = component_labels(m.skin_count, tri.ravel(), np.roll(tri, 1, axis=1).ravel())
    seeds = np.repeat(np.arange(len(m.skin_ranges)), [n for _, _, n in m.skin_ranges])
    owner = np.full(m.skin_count, -1)
    owner[groups[:len(seeds)]] = seeds
    labels = owner[groups]
    if (labels < 0).any() or not np.array_equal(labels[:len(seeds)], seeds):
        raise ValueError("MPM surface has ambiguous component ownership")
    return labels


def replace_proxies(world, new, touched, movement):
    """Retire whole affected proxies. Surviving faces retain their ancestry."""
    from dataclasses import replace

    m = world.mpm
    surface, faces, _ = skin_mesh(world.model)
    count = m.point_count
    ranges = m.skin_ranges or ((0, len(m.x), m.skin_count),)
    owners = _owners(m, faces)
    exposed = np.ones(len(m.x), bool)
    keep = np.zeros(len(ranges), bool)
    for i, (first, stop, _) in enumerate(ranges):
        if not touched[first:stop].any():
            keep[i] = True
            exposed[first:stop] = False
    ids = np.flatnonzero(exposed)
    new.skin_ranges = tuple(part for part, live in zip(ranges, keep) if live)
    retained = np.flatnonzero(keep[owners]) + count
    new.point_ids = ids.astype(np.int32) if len(retained) and len(ids) else None
    new.skin_labels = None
    if len(ids) and new.settings.continuous_embedding is False:
        new.settings = replace(new.settings, continuous_embedding=True)
    # Only pre-existing exposed particles and surviving proxy vertices
    # own contact and plane history. New samples start with fresh rows.
    source = np.full(len(ids), -1, int)
    if count:
        source[np.searchsorted(ids, m.point_ids)] = np.arange(count)
    source = np.r_[source, retained]
    prior = np.flatnonzero(source >= 0)
    offset = np.zeros((len(source), 3))
    offset[:len(ids)] = movement[ids]
    span = world.model.material_slice("mpm")
    x = np.vstack((new.x.numpy()[ids], surface[retained]))
    v = np.vstack((new.v.numpy()[ids], world.velocity[span].numpy()[retained]))
    target = x.copy()
    target[prior] = world.target[span].numpy()[source[prior]] + offset[prior]
    loads = world.force[span].numpy()
    force = np.zeros_like(x)
    force[prior] = loads[source[prior]]
    removed = np.flatnonzero(~keep[owners] & np.any(loads[count:] != 0, axis=1))
    if len(removed):
        # Transfer each load by affine coordinates to preserve its resultant
        # and moment on the material, including a nonuniform particle layout.
        for owner in np.unique(owners[removed]):
            rows = count + removed[owners[removed] == owner]
            first, stop, _ = ranges[owner]
            region = slice(*np.searchsorted(ids, [first, stop]))
            arm = x[region].astype(float)
            center = arm.mean(0)
            arm -= center
            moment = (surface[rows] - center).T @ loads[rows]
            force[region] += loads[rows].sum(0) / len(arm) + arm @ (np.linalg.pinv(arm.T @ arm) @ moment)
    source[prior] += m.nodes
    vertices = triangles = None
    if len(retained):
        remap = np.full(len(surface), -1)
        remap[retained] = len(ids) + np.arange(len(retained))
        triangles = remap[faces[remap[faces[:, 0]] >= 0]]
        labels = np.zeros(len(m.x), np.int32) if new.labels is None else new.labels.numpy()
        fields = np.array([labels[first] for first, _, _ in ranges])
        owners = owners[retained - count]
        labels = np.r_[labels[ids], fields[owners]]
        splits = []
        vertices, triangles, labels = refine_skin(x, triangles, labels, new.settings.spacing, splits)
        new.skin_labels = tensor(labels, "int32")
        if splits:
            extra = len(vertices) - len(x)
            source = np.pad(source, (0, extra), constant_values=-1)
            force = np.pad(force, ((0, extra), (0, 0)))
            v, target, offset = (prolong(a, splits) for a in (v, target, offset))
    changed = np.flatnonzero(np.any(offset != 0, axis=1))
    state = VertexTransfer(source, changed, velocity=v, target=target, force=force)
    return (new, vertices, triangles), state, offset
