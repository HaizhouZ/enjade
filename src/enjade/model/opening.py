"""Clearance and support constraints for material edits."""

from itertools import combinations

import numpy as np

from enjade.common.runtime import host_array


class OpeningConflict(ValueError):
    """The proposed crack is geometrically infeasible before publication."""


def opening_gap(gap, contact=None, thickness=0.0):
    """Keep new surfaces outside the self-contact layer after float32 rounding."""
    if gap is None:
        gap = 0.0
    if not np.isfinite(gap) or gap < 0:
        raise ValueError("Invalid fracture opening")
    if not gap and contact is not None and contact.self_contact:
        return max(contact.radius + 2 * thickness, contact.rest_exclusion) + 4 * contact.dat_epsilon
    return gap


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


def _swept_pairs(lo, hi, minimum, maximum):
    """Stream intersecting swept AABBs. All indices are local to the input lists."""
    if not len(lo) or not len(minimum):
        return
    left = np.flatnonzero(
        np.all((lo <= maximum.max(0)) & (hi >= minimum.min(0)), axis=1)
    )
    if not len(left):
        return
    from scipy.spatial import cKDTree

    tree = cKDTree((minimum + maximum) * 0.5)
    reach = (maximum - minimum).max() * 0.5
    for batch in range(0, len(left), 256):
        ids = left[batch : batch + 256]
        center = (lo[ids] + hi[ids]) * 0.5
        bound = (hi[ids] - lo[ids]).max(1) * 0.5 + reach
        neighbors = tree.query_ball_point(center, np.nextafter(bound, np.inf), p=np.inf)
        a = np.repeat(ids, list(map(len, neighbors)))
        if not len(a):
            continue
        b = np.concatenate(neighbors).astype(int)
        hit = np.all((lo[a] <= maximum[b]) & (hi[a] >= minimum[b]), axis=1)
        a, b = a[hit], b[hit]
        for s in range(0, len(a), 1024):
            yield a[s : s + 1024], b[s : s + 1024]
