"""Event-time material connections across partially cut particle fields."""

from dataclasses import dataclass

import numpy as np

from enjade.common.particle_diagnostics import component_labels


@dataclass(frozen=True)
class Ligament:
    edges: np.ndarray
    law: np.ndarray
    roots: np.ndarray

    def __post_init__(self):
        for array in (self.edges, self.law, self.roots):
            array.flags.writeable = False


def _crossings(x, distance, edges, intersects):
    """Intersect the current material segments with the blade disk."""
    i, j = edges.T
    cross = (distance[i] < 0) != (distance[j] < 0)
    if np.any(cross):
        a, b = i[cross], j[cross]
        t = distance[a] / (distance[a] - distance[b])
        hit = x[a] + t[:, None] * (x[b] - x[a])
        cross[cross] = intersects(hit)
    return cross


def _neighbours(ref, size, group, distance, tol):
    """Reference neighbours within one particle body diagonal across a cut."""
    from scipy.spatial import cKDTree

    left, right = group[distance[group] < 0], group[distance[group] >= 0]
    pairs = cKDTree(ref[left]).sparse_distance_matrix(
        cKDTree(ref[right]),
        np.sqrt(3) * size[group].max() + tol,
        output_type="coo_matrix",
    )
    i, j = left[pairs.row], right[pairs.col]
    horizon = np.sqrt(3) * 0.5 * (size[i] + size[j])
    keep = pairs.data <= horizon + tol
    return np.column_stack((i[keep], j[keep])).astype(np.int32)


def _law(m, x, edges, volume):
    """Elastic central-force links initialized stress-free at insertion."""
    i, j = edges.T
    horizon = np.sqrt(3) * 0.5 * (np.cbrt(volume[i]) + np.cbrt(volume[j]))
    rest = np.linalg.norm(x[i] - x[j], axis=1)
    if np.any(rest <= 0):
        raise ValueError("A material connection requires distinct endpoints")
    # Match 1/2 E strain^2 for homogeneous uniaxial extension in the
    # continuum angular average (mean cos^4 = 1/5, unordered pairs).
    young = np.repeat([law.young for _, law in m.regions], [n for n, _ in m.regions])
    k = (
        (15 / (2 * np.pi))
        * (2 / (1 / young[i] + 1 / young[j]))
        * volume[i]
        * volume[j]
        / (horizon**3 * rest**2)
    )
    law = np.column_stack((rest, k)).astype(np.float32)
    if not np.all(np.isfinite(law)) or np.any(law <= 0):
        raise ValueError("Invalid ligament stiffness or length")
    return law


def cut_ligament(m, x, labels, selected, active, distance, intersects):
    """Plan a partial or repeated cut, without mutating the captured world."""
    edges, laws = [], []
    touched = np.zeros(len(x), dtype=bool)
    old = m.ligament
    if old is not None:
        sever = _crossings(x, distance, old.edges, intersects)
        touched[old.edges[sever].ravel()] = True
        edges.append(old.edges[~sever])
        laws.append(old.law[~sever])

    split = selected.copy()
    partial = np.unique(labels[selected & ~active])
    if len(partial):
        ref = m.material_reference.numpy().astype(float)
        volume = m.volume.numpy().astype(float).reshape(-1)
        size = np.cbrt(volume)
        # Account for rounding coordinates and volumes to FP32.
        tol = 8 * np.finfo(np.float32).eps * np.max(np.abs(ref))
    for label in partial:
        group = np.flatnonzero(labels == label)
        pairs = _neighbours(ref, size, group, distance, tol)
        cut = _crossings(x, distance, pairs, intersects)
        if not cut.any():
            # Sparse samples cannot certify a disconnected cross-section.
            if not len(pairs) and all(
                np.any(active[group] & mask)
                for mask in (distance[group] < 0, distance[group] >= 0)
            ):
                raise ValueError(
                    "Cannot resolve whether this disk disconnects the particle field"
                )
            split[group] = False
            continue
        touched[pairs[cut].ravel()] = True
        if not cut.all():
            edges.append(pairs[~cut])
            laws.append(_law(m, x, pairs[~cut], volume))
    if not split.any() and not touched.any():
        return None
    ids, fields = np.unique(2 * labels + (split & (distance >= 0)), return_inverse=True)
    fields = fields.astype(np.int32)
    if any(len(e) for e in edges):
        ligament, count = components(
            fields, np.concatenate(edges), np.concatenate(laws)
        )
    else:
        ligament, count = None, len(ids)
    return fields, ligament, count, (active & split) | touched


def components(fields, pairs, law):
    """Use the same field connectivity for cutting, failure and momentum."""
    n = int(fields.max()) + 1
    if not len(pairs):
        return None, n
    a, b = fields[pairs].T
    if np.any(a == b):
        raise ValueError("Ligament endpoints must use distinct velocity fields")
    labels = component_labels(n, a, b)
    roots = np.unique(labels, return_index=True)[1].astype(np.int32)
    return Ligament(pairs, law, roots[labels]), len(roots)


@dataclass(frozen=True)
class LinkFailure:
    edges: np.ndarray
    log_strain: np.ndarray
    released_energy: float


def release(m, limit):
    """Remove links whose current tensile log strain exceeds the limit."""
    if not np.isscalar(limit) or not np.isfinite(limit) or limit <= 0:
        raise ValueError("Expected a positive finite ligament strain")
    links = m.ligament
    if links is None:
        return None
    x = m.x.numpy().astype(float)
    i, j = links.edges.T
    rest, k = links.law.T.astype(float)
    length = np.linalg.norm(x[i] - x[j], axis=1)
    failed = np.zeros(len(length), dtype=bool)
    tensile = length > rest
    failed[tensile] = np.log(length[tensile] / rest[tensile]) > limit
    if not failed.any():
        return None
    keep = ~failed
    updated, count = components(m.labels.numpy(), links.edges[keep], links.law[keep])
    loss = 0.5 * np.sum(k[failed] * (length[failed] - rest[failed]) ** 2)
    event = LinkFailure(
        links.edges[failed], np.log(length[failed] / rest[failed]), float(loss)
    )
    return updated, count, event


def opening_mask(old, new, labels, fields, touched, side):
    """Move whole disconnected pieces only. Never stretch surviving links."""
    original = labels if old is None else old.roots[labels]
    selected = np.isin(original, np.unique(original[touched]))
    pieces = fields if new is None else new.roots[fields]
    left = np.unique(pieces[selected & (side < 0)])
    right = np.unique(pieces[selected & (side > 0)])
    if np.intersect1d(left, right).size:
        raise ValueError("A surviving ligament prevents an imposed opening")
    return selected
