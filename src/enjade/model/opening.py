"""Conservative geometric checks for instantaneous material opening.

Only the event moves. The solve has already accepted the obstacle positions.
"""

from itertools import combinations

import numpy as np

from enjade.common.runtime import host_array


class OpeningConflict(ValueError):
    """The proposed crack is geometrically infeasible before publication."""


def mesh_gap(model, gap, thickness):
    """Set the opening from the edited material, independent of other proxies."""
    if gap is None:
        gap = (
            2.2 * (thickness + model.contact.radius)
            if model.contact.self_contact
            else 0.0
        )
    if not np.isfinite(gap) or gap < 0:
        raise ValueError("Invalid fracture opening")
    return gap


def require_separation(model, gap):
    if model.contact.self_contact and gap == 0:
        raise ValueError("A self-contacting mesh cut requires a positive opening")


def support_planes(model):
    """Match the solver's force gap, without adding the search margin."""
    if not len(model.planes):
        return None
    planes = host_array(model.planes, np.float64).copy()
    planes[:, 3] += model.contact.effective_plane_radius
    return planes


def plane_translation(planes, pos, offset, thickness):
    """Least common translation keeping the opening inside all support planes.

    Solve min |u|² subject to N u >= b in R³. At the optimum up to three
    independent active planes span u. A common translation preserves each
    child's deformation and the relative opening, unlike clipping vertices.
    """
    normal = planes[:, :3]
    length = np.linalg.norm(normal, axis=1)
    N = normal / length[:, None]
    distance = pos @ N.T - planes[:, 3] / length - thickness[:, None]
    # Preserve existing tolerances without increasing an existing penetration.
    b = (-np.maximum(distance, 0) - offset @ N.T).max(axis=0)
    if np.all(b <= 0):
        return np.zeros(3)
    best = None
    for k in range(1, min(3, len(N)) + 1):
        for subset in combinations(range(len(N)), k):
            ids = list(subset)
            A = N[ids]
            u = np.linalg.lstsq(A, b[ids], rcond=1.0e-12)[0]
            if np.all(N @ u >= b - 1e-12) and (best is None or u @ u < best @ best):
                best = u
    if best is None:
        raise OpeningConflict(
            "Insufficient clearance to open the cut between support planes"
        )
    return best


def _separated(a, b, width, born=None, normal_hint=None):
    """Certify clearance of paired triangles during linear vertex motion.

    The second axis stores both times. For any fixed direction the nine
    pairwise projected distances are affine in time. The same signed bound
    at both endpoints therefore suffices, even when both faces move. A
    point obstacle uses one vertex at each time.
    """
    origin = a[:, :1, :1]
    a, b = a - origin, b - origin
    scale = np.maximum(np.abs(a).max((1, 2, 3)), np.abs(b).max((1, 2, 3)))
    eps = 16 * np.finfo(float).eps * scale
    width = width + eps
    safe = np.zeros(len(a), bool)
    pending = np.arange(len(a))

    def test(axis):
        norm = np.linalg.norm(axis, axis=-1)
        x = np.einsum("ntij,nkj->ntik", a, axis)
        y = np.einsum("ntij,nkj->ntik", b, axis)
        # On a split feature the effective thickness grows from zero.
        # A common signed axis proves separation throughout the opening,
        # even though the two copies coincide at t=0.
        for gap in (x.min(2) - y.max(2), y.min(2) - x.max(2)):
            limit = width[:, None] * norm
            first = gap[:, 0] > limit
            if born is not None:
                first |= born[:, None] & (gap[:, 0] >= -eps[:, None] * norm)
            safe[pending] |= np.any(first & (gap[:, 1] > limit), axis=1)

    if normal_hint is not None:
        test(np.broadcast_to(normal_hint, (len(a), 1, 3)))
        if safe.all():
            return safe
        pending = np.flatnonzero(~safe)
        a, b = a[pending], b[pending]
        width, eps = width[pending], eps[pending]
        if born is not None:
            born = born[pending]
    for t in (0, 1):
        p, q = a[:, t], b[:, t]
        u, v = np.roll(p, -1, axis=1) - p, np.roll(q, -1, axis=1) - q
        # For two copies of a snapped edge the blade may no longer be
        # perpendicular. Project its direction across the original edge.
        if t == 0 and normal_hint is not None:
            for edge in (u, v):
                test(np.cross(edge, np.cross(normal_hint, edge)))
            if safe.all():
                return safe
        normal = np.cross(u[:, 0], u[:, 1])[:, None]
        if q.shape[1] != 1:
            normal = np.concatenate(
                (normal, np.cross(v[:, 0], v[:, 1])[:, None]), axis=1
            )
        test(normal)
        if safe.all():
            return safe
        if q.shape[1] == 1:
            # A point can pass a rounded edge obliquely. Directions at
            # either endpoint alone can miss the closest approach. Try
            # relative motion at each corner against both incident edges.
            test(np.cross(normal, u))
            r = p - q
            path = (a[:, 1 - t] - b[:, 1 - t]) - r
            test(np.cross(path, u))
            test(np.cross(path, np.roll(u, 1, axis=1)))
            s = np.sum(r * path, axis=-1) / np.maximum(
                np.sum(path * path, axis=-1), 1e-300
            )
            test(r - np.clip(s, -1, 0)[..., None] * path)
            h = np.sum(r * u, axis=-1) / np.maximum(np.sum(u * u, axis=-1), 1e-300)
            test(r - np.clip(h, -1, 0)[..., None] * u)
            if safe.all():
                return safe
            continue
        # Edge-edge and coplanar separating axes.
        test(np.cross(u[:, :, None], v[:, None]).reshape(-1, 9, 3))
        for i, e in enumerate((u, v)):
            test(np.cross(normal[:, i : i + 1], e))
        if safe.all():
            return safe
        # Rounded corners and edges, also needed for a point near a rim.
        for base, edge, other in ((p, u, q), (q, v, p)):
            r = other[:, None] - base[:, :, None]
            d = edge[:, :, None]
            s = np.sum(r * d, -1) / np.maximum(np.sum(d * d, -1), 1e-300)
            closest = r - np.clip(s, 0, 1)[..., None] * d
            test(closest.reshape(-1, 9, 3))
    return safe


def _self_clear(start, end, faces_a, faces_b, thickness, source, motion, normal):
    """Check disjoint VT and EE features, including incident face pairs.

    A shared edge does not exempt the far vertex of one triangle from
    crossing the other. Only skip features sharing an actual vertex or
    undergoing a common translation. The source IDs identify newly split
    lips, which start coincident and must immediately move apart.
    """
    # A common blade axis often separates entire opposing caps. At
    # zero thickness a weak initial separation and strict final separation
    # suffice for all t > 0. Recheck every unresolved feature below.
    if not thickness.any():
        x, y = start[faces_a], start[faces_b]
        p, q = end[faces_a], end[faces_b]
        origin = x[:, :1]
        x, y = (x - origin) @ normal, (y - origin) @ normal
        p, q = (p - origin) @ normal, (q - origin) @ normal
        separated = ((x.min(1) >= y.max(1)) & (p.min(1) > q.max(1))) | (
            (y.min(1) >= x.max(1)) & (q.min(1) > p.max(1))
        )
        if separated.all():
            return True
        faces_a, faces_b = faces_a[~separated], faces_b[~separated]
    # Repeated indices let the same projection test represent points and
    # segments with the same endpoint convention as triangles.
    vertices = np.repeat(np.arange(3)[:, None], 3, axis=1)
    edges = np.array([[0, 1, 0], [1, 2, 1], [2, 0, 2]])
    tri = np.broadcast_to(np.arange(3), (3, 3))
    left = np.vstack((vertices, tri, np.repeat(edges, 3, axis=0)))
    right = np.vstack((tri, vertices, np.tile(edges, (3, 1))))
    a = faces_a[:, left].reshape(-1, 3)
    b = faces_b[:, right].reshape(-1, 3)
    disjoint = (a[:, :, None] != b[:, None]).all((1, 2))
    fixed = motion[a[:, :1]]
    relative = (motion[a] != fixed).any(1) | (motion[b] != fixed).any(1)
    a, b = a[disjoint & relative], b[disjoint & relative]
    if not len(a):
        return True
    width = thickness[a].max(1) + thickness[b].max(1)
    x = np.stack((start[a], end[a]), axis=1)
    y = np.stack((start[b], end[b]), axis=1)
    hit = np.all(
        (x.min((1, 2)) <= y.max((1, 2)) + width[:, None])
        & (y.min((1, 2)) <= x.max((1, 2)) + width[:, None]),
        axis=1,
    )
    if not hit.any():
        return True
    born = (source[a[hit, :, None]] == source[b[hit, None]]).any((1, 2))
    return _separated(x[hit], y[hit], width[hit], born, normal).all()


def _separate_translations(start, end, faces, motion, thickness, normal):
    """Certify a whole component by the ordered projections of rigid pieces.

    A single separating direction for the start and end of each interval
    also separates every intermediate linear combination. Snapped edges,
    finite crack fronts and nonzero contact skins may need the full sweep.
    """
    labels = motion[faces]
    if not np.all(labels == labels[:, :1]):
        return False
    ids = np.unique(faces)
    if thickness[ids].any():
        return False
    _, inverse = np.unique(motion[ids], return_inverse=True)
    inverse = inverse.ravel()
    n = inverse.max() + 1
    if n == 1:
        return True
    origin = start[ids[0]]
    p = start[ids] - origin
    q = end[ids] - origin
    err = 16 * np.finfo(float).eps * max(np.abs(p).max(), np.abs(q).max())
    projection = np.column_stack((p @ normal, q @ normal))
    lo = np.full((n, 2), np.inf)
    hi = np.full((n, 2), -np.inf)
    np.minimum.at(lo, inverse, projection)
    np.maximum.at(hi, inverse, projection)
    order = np.argsort(lo[:, 1])
    gaps = lo[order[1:]] - hi[order[:-1]]
    return np.all(gaps[:, 0] >= -err) and np.all(gaps[:, 1] > err)


def _swept_pairs(lo, hi, minimum, maximum):
    """Stream intersecting swept AABBs. All indices are local to the input lists."""
    if not len(lo) or not len(minimum):
        return
    left = np.flatnonzero(
        np.all((lo <= maximum.max(0)) & (hi >= minimum.min(0)), axis=1)
    )
    if not len(left):
        return
    # A few queries cost less than constructing an index. The same
    # narrow phase and pair coverage apply in either case.
    tree = None
    if len(left) > len(minimum).bit_length():
        from scipy.spatial import cKDTree

        tree = cKDTree((minimum + maximum) * 0.5)
        reach = (maximum - minimum).max() * 0.5
    for batch in range(0, len(left), 256):
        ids = left[batch : batch + 256]
        if tree is None:
            neighbors = [
                np.flatnonzero(np.all((minimum <= hi[k]) & (maximum >= lo[k]), axis=1))
                for k in ids
            ]
        else:
            center = (lo[ids] + hi[ids]) * 0.5
            bound = (hi[ids] - lo[ids]).max(1) * 0.5 + reach
            neighbors = tree.query_ball_point(
                center, np.nextafter(bound, np.inf), p=np.inf
            )
        a = np.repeat(ids, list(map(len, neighbors)))
        if not len(a):
            continue
        b = np.concatenate(neighbors).astype(int)
        if tree is not None:
            hit = np.all((lo[a] <= maximum[b]) & (hi[a] >= minimum[b]), axis=1)
            a, b = a[hit], b[hit]
        for s in range(0, len(a), 1024):
            yield a[s : s + 1024], b[s : s + 1024]


def _check_pairs(
    start, end, indices, thickness, groups, moving, source, motion, normal
):
    """Cull whole groups, then verify overlapping swept boxes in batches."""
    pad = thickness[indices].max(1)
    lo = np.minimum(start, end)[indices].min(1) - pad[:, None]
    hi = np.maximum(start, end)[indices].max(1) + pad[:, None]
    check_self = source is not None
    if check_self:
        labels = motion[indices[groups >= 0]]
        # Material faces precede external proxies. Tags are local to the
        # original component, including any untouched components.
        translation = np.full(len(indices), -1, int)
        translation[groups >= 0] = np.where(
            (labels == labels[:, :1]).all(1), labels[:, 0], -1
        )
    for group in np.unique(groups[moving]):
        own = groups == group
        left = np.flatnonzero(moving & own)
        candidates = ~own & (~moving | (groups > group))
        if check_self and not _separate_translations(
            start, end, indices[own], motion, thickness, normal
        ):
            candidates |= own
        right = np.flatnonzero(
            candidates
            & np.all((lo <= hi[left].max(0)) & (hi >= lo[left].min(0)), axis=1)
        )
        for a, b in _swept_pairs(lo[left], hi[left], lo[right], hi[right]):
            i, j = left[a], right[b]
            if check_self:
                keep = (groups[j] != group) | (
                    (~moving[j] | (i < j))
                    & ((translation[i] < 0) | (translation[i] != translation[j]))
                )
                i, j = i[keep], j[keep]
                if not len(i):
                    continue
            same = groups[j] == group
            if same.any():
                if not _self_clear(
                    start,
                    end,
                    indices[i[same]],
                    indices[j[same]],
                    thickness,
                    source,
                    motion,
                    normal,
                ):
                    raise OpeningConflict(
                        "Cut opening violates mesh self-contact clearance"
                    )
                i, j = i[~same], j[~same]
                if not len(i):
                    continue

            def sweep(k):
                return np.stack((start[indices[k]], end[indices[k]]), axis=1)

            if not _separated(sweep(i), sweep(j), pad[i] + pad[j]).all():
                raise OpeningConflict(
                    "Cut opening intersects another surface or lacks clearance"
                )


def check_sample_sweeps(start, end, radii, tri0, tri1, skin):
    """Use one relative point/triangle sweep for either direction of an edit."""
    if not len(start) or not len(tri0):
        return
    pad = radii + np.finfo(np.float32).eps * np.maximum(
        1, np.maximum(np.abs(start), np.abs(end)).max(axis=1)
    )
    minimum = np.minimum(start, end) - pad[:, None]
    maximum = np.maximum(start, end) + pad[:, None]
    lo = np.minimum(tri0, tri1).min(axis=1) - skin[:, None]
    hi = np.maximum(tri0, tri1).max(axis=1) + skin[:, None]
    for k, i in _swept_pairs(lo, hi, minimum, maximum):
        tri = np.stack((tri0[k], tri1[k]), axis=1)
        samples = np.stack((start[i], end[i]), axis=1)[:, :, None, :]
        if not _separated(tri, samples, pad[i] + skin[k]).all():
            raise OpeningConflict(
                "Cut opening intersects a particle or mesh or lacks clearance"
            )


def check_mesh_opening(
    model, q, start, offset, faces, thickness, component, ends, normal, *, replaced=None
):
    """Check self-contact, other components, rigid surfaces and MPM contact proxies."""
    if model.analytic_collision:
        raise ValueError("Open mesh cuts require mesh collision geometry")
    end = (start + offset).astype(np.float32).astype(float)
    moving = np.any(offset[faces] != 0, axis=(1, 2))
    groups = component[faces[:, 0]]
    if not moving.any():
        return
    source = motion = None
    if model.contact.self_contact:
        source = np.unique(ends, axis=0, return_inverse=True)[1].ravel()
        motion = np.unique(offset, axis=0, return_inverse=True)[1].ravel()
    m = model.mpm
    # The remeshed block is the FEM tail by default. A rod replaces only
    # one strand, leaving every other tube and any attached mesh stationary.
    if replaced is None:
        replaced = (m.fem_offset if m is not None else 0, model.soft_vertex_count)
    first, stop = replaced
    if first or stop != len(q):
        exterior = host_array(model.surface_triangles)
        ext = exterior[(exterior[:, 0] < first) | (exterior[:, 0] >= stop)]
        if m is not None and m.particle_contacts:
            samples = q[m.nodes : m.fem_offset].astype(float)
            radii = host_array(model.data.collision_thickness)[
                m.nodes : m.fem_offset
            ].astype(float)
            active = faces[moving]
            check_sample_sweeps(
                samples,
                samples,
                radii,
                start[active],
                end[active],
                thickness[active].max(1),
            )
        if len(ext):
            ids, inv = np.unique(ext, return_inverse=True)
            faces = np.vstack((faces, inv.reshape(ext.shape) + len(start)))
            start = np.vstack((start, q[ids]))
            end = np.vstack((end, q[ids]))
            thickness = np.r_[
                thickness, host_array(model.data.collision_thickness)[ids]
            ]
            moving = np.r_[moving, np.zeros(len(ext), bool)]
            groups = np.r_[groups, np.full(len(ext), -1)]
    if source is None and np.all(groups == groups[0]):
        return
    _check_pairs(start, end, faces, thickness, groups, moving, source, motion, normal)
