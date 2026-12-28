"""Shared fracture geometry and conforming simplex subdivision."""

from dataclasses import dataclass
from itertools import combinations

import numpy as np

from enjade.common.runtime import host_array


@dataclass(frozen=True)
class Split:
    # Parent simplex and signed side for every child. Vertex state interpolates
    # between old nodes ends[:,0] and ends[:,1] with the given fraction.
    parents: np.ndarray
    side: np.ndarray
    ends: np.ndarray
    fraction: np.ndarray

    def interpolate(self, values, *, offset=0):
        a, b = self.ends.T - offset if offset else self.ends.T
        data = host_array(values)
        f = self.fraction.reshape((-1,) + (1,) * (data.ndim - 1))
        return (1 - f) * data[a] + f * data[b]


def _plane(point, normal):
    p, n = np.asarray(point, float), np.asarray(normal, float)
    if (
        p.shape != (3,)
        or n.shape != (3,)
        or not np.isfinite([p, n]).all()
        or np.linalg.norm(n) < 1e-12
    ):
        raise ValueError("Expected a finite point and nonzero plane normal")
    return p, n / np.linalg.norm(n)


def _stroke(p, n, radius, end):
    """Extent of a loaded patch in the fracture plane."""
    if end is None:
        return None
    q = np.asarray(end, float)
    if q.shape != (3,) or not np.isfinite(q).all() or not 0 < radius < np.inf:
        raise ValueError(
            "Crack extent needs a finite endpoint and finite positive radius"
        )
    travel = q - p
    length = np.linalg.norm(travel)
    if abs(travel @ n) > 1e-7 * length:
        raise ValueError("Crack extent must lie in the cutting plane")
    return travel - (travel @ n) * n if length else None


def _radial(offset, travel):
    """Distance to the whole segment, including the two rounded ends."""
    if travel is not None:
        u = np.clip((offset @ travel) / (travel @ travel), 0.0, 1.0)
        offset = offset - u[..., None] * travel
    return np.linalg.norm(offset, axis=-1)


def split(q, cells, p, n, radius, clearance, component=None, travel=None, fixed=None):
    """Bisect crossing edges in a global order for conforming tet faces."""
    dist = (q - p) @ n
    if cells.shape[1] == 4 and np.isfinite(radius) and component is not None:
        # Advance by one ring of loaded material elements. A deformed edge
        # can be longer than its rest spacing even before the first split.
        incident = component[cells].any(1)
        side = np.where(dist[cells].sum(1) > 0, 1, -1)
        shared = np.intersect1d(
            cells[incident & (side < 0)], cells[incident & (side > 0)]
        )
        active = np.zeros(len(q), bool)
        active[shared] = True
        if fixed is not None:
            active &= ~fixed
        return separate_nodes(cells, side, active)
    dist[abs(dist) < 1e-7] = 0
    if component is not None:
        dist[~component] = 1.0
    if clearance and cells.shape[1] == 4:
        # Snap narrow tet cuts to an existing face/edge. Never collapse
        # all four signed distances of the same parent to zero.
        near = abs(dist) < clearance
        flat = near[cells].all(axis=1)
        if np.any(flat):
            near[cells[flat, np.argmax(abs(dist[cells[flat]]), axis=1)]] = False
        dist[near] = 0.0
    elif clearance:
        # A narrow child may put its opposite vertex inside the thickness
        # of a neighbouring face even in the reference configuration.
        # Route those cuts through existing rings / bundle cross sections.
        spans = dist[cells]
        active = cells[(spans.min(1) < 0) & (spans.max(1) > 0)]
        x = q[active]
        height = np.linalg.norm(np.cross(x[:, 1] - x[:, 0], x[:, 2] - x[:, 0]), axis=1)
        height /= np.linalg.norm(x - np.roll(x, 1, axis=1), axis=2).max(1)
        for row, h in zip(active, height):
            row = row[dist[row] != 0]
            if len(row) < 2 or not dist[row].min() < 0 < dist[row].max():
                continue
            near = np.min(abs(dist[row]))
            width = abs(dist[row]).max() + near
            if near * h < 1.25 * clearance * width:
                delta = dist[row[np.argmin(abs(dist[row]))]]
                # Resolve midpoint ties consistently across adjacent faces.
                if abs(dist[row].min() + dist[row].max()) < 1e-7:
                    delta = dist[row].min()
                dist[row[abs(dist[row] - delta) < 1e-7]] = 0
    if not dist.min() < 0 < dist.max():
        return None
    # Preserve intact simplices in a vectorized pass. Only true crossings
    # require recursion, regardless of mesh size.
    samples = dist[cells]
    mixed = (samples.min(1) < 0) & (samples.max(1) > 0)
    # Restrict bisection to edges incident to the crack disk. Every
    # simplex sharing a selected edge must bisect it, including neighbours
    # just outside the disk, otherwise the mesh develops hanging nodes.
    selected = None
    if np.isfinite(radius):
        selected = set()
        for row in cells[mixed]:
            cuts = []
            touches = any(
                dist[i] == 0 and _radial(q[i] - p, travel) <= radius for i in row
            )
            for a, b in combinations(sorted(row), 2):
                if dist[a] * dist[b] < 0:
                    cuts.append((a, b))
                    f = dist[a] / (dist[a] - dist[b])
                    touches |= _radial(q[a] + f * (q[b] - q[a]) - p, travel) <= radius
            if touches:
                selected.update(cuts)
        for k in np.flatnonzero(mixed):
            mixed[k] = any(
                pair in selected for pair in combinations(sorted(cells[k]), 2)
            )
    intact = np.flatnonzero(~mixed)
    children = []
    parent = []
    crossing = {}
    for k in np.flatnonzero(mixed):
        stack = [list(cells[k])]
        while stack:
            row = stack.pop()
            edge = next(
                (
                    (a, b)
                    for a, b in combinations(sorted(row), 2)
                    if b < len(q)
                    and dist[a] * dist[b] < 0
                    and (selected is None or (a, b) in selected)
                ),
                None,
            )
            if edge is None:
                children.append(row)
                parent.append(k)
                continue
            mid = crossing.setdefault(edge, len(q) + len(crossing))
            for endpoint in edge:
                half = row.copy()
                half[half.index(endpoint)] = mid
                stack.append(half)
    parents = np.concatenate((intact, np.asarray(parent, dtype=int)))
    rows = np.concatenate(
        (cells[intact], np.asarray(children, dtype=int).reshape(-1, cells.shape[1]))
    )
    extended = np.pad(dist, (0, len(crossing)))
    signed = np.sign(extended[rows].sum(1)).astype(int)
    # Global IDs encode the cut side only inside the disk. Outside it
    # both incident elements refer to a single shared vertex.
    ids = np.arange(len(q))
    ends = np.vstack(
        (
            np.column_stack((ids, ids)),
            np.asarray(list(crossing), dtype=int).reshape(-1, 2),
        )
    )
    a, b = ends.T
    f = np.divide(dist[a], dist[a] - dist[b], where=a != b, out=np.zeros(len(a)))
    split = extended == 0
    if np.isfinite(radius):
        split &= (
            _radial((1 - f[:, None]) * q[a] + f[:, None] * q[b] - p, travel) <= radius
        )
        # A finite crack terminates at prescribed edges, like a loaded tear.
        if fixed is not None:
            split &= ~(fixed[a] & fixed[b])
    return _separate(rows, parents, signed, split, ends, f, cells)


def separate_nodes(cells, side, active):
    ids = np.arange(len(active))
    return _separate(cells, np.arange(len(cells)), side, active,
                     np.column_stack((ids, ids)), np.zeros(len(ids)), cells)


def _separate(rows, parents, signed, split, ends, f, cells):
    tags = 3 * rows + 1 + split[rows] * signed[:, None]
    unique, inverse = np.unique(tags, return_inverse=True)
    vertices = unique // 3
    lip = unique % 3 - 1
    if not np.intersect1d(vertices[lip < 0], vertices[lip > 0]).size:
        return None
    ends = ends[vertices]
    fraction = f[vertices]
    mapping = Split(parents, signed, ends, fraction)
    triangles = inverse.reshape(rows.shape)
    basis = np.broadcast_to(
        np.eye(cells.shape[1]), (*rows.shape, cells.shape[1])
    ).copy()
    if len(rows) > len(cells):
        changed = np.bincount(parents)[parents] > 1
        new = triangles[changed]
        t = fraction[new, None]
        old = cells[parents[changed], None, :]
        basis[changed] = (1 - t) * (ends[new, 0, None] == old) + t * (
            ends[new, 1, None] == old
        )
    return mapping, triangles, basis, lip


def fracture_score(F, critical_strain, plastic_limit, alpha):
    """Return normalized tensile load and the principal direction per sample."""
    U, s, _ = np.linalg.svd(F, full_matrices=False)
    if (critical_strain is None) == (plastic_limit is None):
        raise ValueError("Supply one elastic or accumulated plastic strain limit")
    limit = np.broadcast_to(
        critical_strain if plastic_limit is None else plastic_limit, (len(F),)
    )
    if not np.isfinite(limit).all() or np.any(limit <= 0):
        raise ValueError("Expected positive finite critical strain")
    if plastic_limit is not None:
        if alpha is None:
            raise ValueError("Plastic strain fracture requires clay or J2 tetrahedra")
        score = np.where(s[:, 0] > 1, alpha.reshape(-1) / limit, 0)
    else:
        score = np.log(s[:, 0]) / limit
    return score, U[:, :, 0]
