"""Cloth scene construction helpers; native membrane and hinge inputs."""

import numpy as np
import numpy.typing as npt

from enjade.backend import runtime as gpu


def rectangular_cloth_mesh(
    origin: npt.ArrayLike,
    *,
    n: object = 11,
    size: float = 0.05,
) -> tuple[gpu.Tensor, gpu.Tensor]:
    """Alternating triangle grid in metres, with material-independent geometry."""
    if (
        not isinstance(n, (int, np.integer))
        or n < 2
        or not np.isfinite(size)
        or size <= 0
        or np.shape(origin) != (3,)
        or not np.isfinite(np.asarray(origin)).all()
    ):
        raise ValueError("Finite origin, positive size and at least two nodes required")
    from enjade.core.layout.mesh import grid

    return grid(origin, n.__index__(), size)
