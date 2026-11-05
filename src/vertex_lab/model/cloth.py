"""Cloth scene construction helpers; native membrane and hinge inputs."""

import numpy as np


def rectangular_cloth_mesh(origin, *, n=11, size=0.05):
    """Alternating triangle grid in metres, with material-independent geometry."""
    if (
        not isinstance(n, (int, np.integer))
        or n < 2
        or not np.isfinite(size)
        or size <= 0
        or np.shape(origin) != (3,)
        or not np.isfinite(origin).all()
    ):
        raise ValueError("Finite origin, positive size and at least two nodes required")
    from vertex_lab.model.mesh import grid

    return grid(origin, n, size)
