"""Mechanical state transfers at a material split."""

import numpy as np


def point_loads(source, mass, loads):
    """Transfer nodal forces or couples with the same virtual work.

    Interior samples (source -1) carry no point load. Only copies of an
    original node share its load, in proportion to their new lumped masses.
    For the interpolation A this gives A.T @ new_load == old_load.
    """
    direct = source >= 0
    parent = source[direct]
    # In a mixed world the original mesh follows the solver grid.
    local = parent - parent.min()
    weights = mass[direct]
    fractions = weights / np.bincount(local, weights)[local]
    result = np.zeros((len(source), loads.shape[1]), dtype=loads.dtype)
    result[direct] = fractions[:, None] * loads[parent]
    return result


def _inertia(r, mass):
    covariance = r.T @ (mass[:, None] * r)
    return np.eye(3) * np.trace(covariance) - covariance


def centered_opening(offset, mass):
    """Subtract the center-of-mass displacement of the movable samples."""
    return offset - np.average(offset, axis=0, weights=mass)


def opening_modes(modes, mass, gap):
    """Scale unit bank displacements to impose the gap with zero first moment."""
    weight = mass @ modes
    if not np.isfinite(weight).all() or np.any(weight <= 0):
        raise ValueError("Opening requires two supported mobile banks")
    return modes @ centered_opening(np.array([-0.5, 0.5]) * gap, weight)


def strand_opening(length, pins, left):
    """1D harmonic lift from a free tip to the nearest prescribed section."""
    if not pins.any():
        return np.ones(len(pins))
    s = np.r_[0.0, np.cumsum(length)]
    if left:
        start = s[np.flatnonzero(pins)[-1]]
        return np.maximum(s - start, 0) / (s[-1] - start)
    stop = s[np.flatnonzero(pins)[0]]
    return np.maximum(stop - s, 0) / stop


def mesh_opening(reference, cells, free, lip, mass, jump):
    """Extend a cut displacement between opposed clamps in material space.

    The harmonic coordinates are one at their own bank, zero on the
    opposite bank and at clamps. Integrate the squared gradient with
    linear basis functions for both surface and volume elements.
    """
    from scipy.sparse import coo_matrix
    from scipy.sparse.linalg import spsolve

    if np.any(lip[~free]):
        raise ValueError("Opening intersects a fixed section")
    modes = np.column_stack((lip < 0, lip > 0)).astype(float)
    inner = free & (lip == 0)
    if inner.any():
        x = reference[cells]
        basis = x[:, 1:] - x[:, :1]
        metric = basis @ basis.transpose(0, 2, 1)
        scale = np.linalg.det(metric)
        if np.any(scale <= 0):
            raise ValueError("Singular element in opening map")
        # The same dimension-dependent factorial multiplies every cell.
        d = basis.shape[1]
        D = np.column_stack((-np.ones(d), np.eye(d)))
        K = (D.T @ np.linalg.inv(metric) @ D) * np.sqrt(scale)[:, None, None]
        rows = np.repeat(cells, d + 1, axis=1).ravel()
        cols = np.tile(cells, (1, d + 1)).ravel()
        A = coo_matrix((K.ravel(), (rows, cols)), shape=(len(mass),) * 2).tocsr()
        A = A[inner]
        modes[inner] = spsolve(A[:, inner], -(A @ modes)).reshape(-1, 2)
    return opening_modes(modes, mass, 1.0)[:, None] * jump


def transport_affine(start, end, gradient, spacing):
    """Keep each material point's intrinsic APIC momentum and strain rate.

    In units of spacing squared D is the diagonal second moment of the
    center-to-corner transfer. Solve skew((G + W) D_new) = skew(G D_old)
    with W skew. Its three independent equations have positive denominators.
    """
    moved = np.any(start != end, axis=1)
    result = gradient.copy()
    if not moved.any():
        return result

    def moment(x):
        phase = (x[moved] / spacing - 0.5) % 1.0
        return 0.25 + phase * (1.0 - phase)

    before, after = moment(start), moment(end)
    delta = before - after
    g = gradient[moved].astype(float).reshape(-1, 3, 3)
    for i, j in ((0, 1), (1, 2), (2, 0)):
        w = (g[:, i, j] * delta[:, j] - g[:, j, i] * delta[:, i]) / (
            after[:, i] + after[:, j]
        )
        g[:, i, j] += w
        g[:, j, i] -= w
    result[moved] = g.reshape(-1, 9)
    return result


def balance_split(
    start, end, mass, velocity, children, *, free=None, parent_state=None, sections=None
):
    """Correct the angular momentum of one split without inter-child impulse.

    start and end are the parent and child positions. When subdivision
    changes the quadrature, parent_state supplies the old masses and velocities.
    Absolute motion of a translated support does not contribute intrinsic spin.
    """
    if free is None:
        free = np.ones(len(mass), dtype=bool)
    if not free.any():
        return
    # Express both moments in the parent's translating frame. For particles
    # the quadrature is unchanged and only the opening contributes.
    m, v = parent_state if parent_state is not None else (mass, velocity)
    mean = np.average(v, axis=0, weights=m)
    if parent_state is None:
        delta = np.cross(start - end, mass[:, None] * (velocity - mean)).sum(0)
    else:
        center = np.average(start, axis=0, weights=m)
        delta = np.cross(start - center, m[:, None] * (v - mean)).sum(0)
        delta -= np.cross(end - center, mass[:, None] * (velocity - mean)).sum(0)

    # Each child's free nodes have their own center. Local differences keep
    # a singleton's arm exactly zero, even far from the world origin.
    _, first, ids = np.unique(children[free], return_index=True, return_inverse=True)
    x = end[free]
    weights = mass[free]
    local = x - x[first[ids]]
    total = np.bincount(ids, weights)
    centers = np.column_stack([np.bincount(ids, weights * a) / total for a in local.T])
    arm = local - centers[ids]
    inertia = _inertia(arm, weights)
    if sections is None:
        spin = np.linalg.pinv(inertia, rcond=1e-10) @ delta
    else:
        old_spin, tensors, omega = sections
        delta += old_spin - np.einsum("nij,nj->i", tensors, omega)
        spin = np.linalg.solve(inertia + tensors[free].sum(0), delta)
        omega[free] += spin
    velocity[free] += np.cross(spin, arm)
