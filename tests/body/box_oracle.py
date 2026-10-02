"""Independent double-precision separating-axis check for two test cuboids."""

import numpy as np


def separating_gap(points, rotations):
    axes = [r.T for r in rotations]
    directions = [*axes[0], *axes[1]]
    directions += [np.cross(a, b) for a in axes[0] for b in axes[1]]
    gaps = []
    for axis in directions:
        length = np.linalg.norm(axis)
        if length > 1e-10:
            a, b = [q @ (axis / length) for q in points]
            gaps.append(max(a.min() - b.max(), b.min() - a.max()))
    return float(max(gaps))
