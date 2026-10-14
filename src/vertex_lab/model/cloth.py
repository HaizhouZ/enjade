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
    from vertex_lab.model.preparation import grid

    return grid(origin, n, size)


def area_lumped_mass(q, faces, areal_density):
    """Lump one third of each rest triangle's mass to each incident vertex."""
    from vertex_lab.model.preparation import shell_mass

    return shell_mass(q, faces, areal_density)


def rectangular_cloth(origin, *, n=11, size=0.05, density=0.16):
    """Legacy grid helper; density is AREAL mass in kg/m², not kg/m³."""
    if not np.isfinite(density) or density <= 0:
        raise ValueError("Positive finite areal density required")
    q, faces = rectangular_cloth_mesh(origin, n=n, size=size)
    return q, faces, area_lumped_mass(q, faces, density)


def map_plate_bending(model, modulus):
    """Map source plate modulus to the native length-weighted hinge law."""
    from vertex_lab.model.preparation import plate_bending

    plate_bending(model, modulus)
