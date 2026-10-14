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
    spacing = size / (n - 1)
    q = np.array(
        [
            [origin[0] + i * spacing, origin[1] + j * spacing, origin[2]]
            for j in range(n)
            for i in range(n)
        ]
    )
    faces = []
    for j in range(n - 1):
        for i in range(n - 1):
            a = j * n + i
            b = a + 1
            d = a + n
            c = d + 1
            faces += [(a, b, d), (b, c, d)] if (j + i) & 1 else [(a, b, c), (a, c, d)]
    return q, np.array(faces)


def area_lumped_mass(q, faces, areal_density):
    """Lump one third of each rest triangle's mass to each incident vertex."""
    area = (
        np.linalg.norm(
            np.cross(q[faces[:, 1]] - q[faces[:, 0]], q[faces[:, 2]] - q[faces[:, 0]]),
            axis=1,
        )
        / 2
    )
    mass = np.zeros(len(q))
    for col in range(3):
        np.add.at(mass, faces[:, col], area * areal_density / 3)
    return mass


def rectangular_cloth(origin, *, n=11, size=0.05, density=0.16):
    """Legacy grid helper; density is AREAL mass in kg/m², not kg/m³."""
    if not np.isfinite(density) or density <= 0:
        raise ValueError("Positive finite areal density required")
    q, faces = rectangular_cloth_mesh(origin, n=n, size=size)
    return q, faces, area_lumped_mass(q, faces, density)


def map_plate_bending(model, modulus):
    """Map source plate modulus to the native length-weighted hinge law."""
    areas = {}
    for tri, area in zip(model.data["tri_indices"], model.data["tri_areas"]):
        for a, b in ((0, 1), (1, 2), (2, 0)):
            key = tuple(sorted((int(tri[a]), int(tri[b]))))
            areas[key] = areas.get(key, 0.0) + float(area)
    for index, (edge, length) in enumerate(
        zip(model.data["edge_indices"], model.data["edge_rest_length"])
    ):
        if edge[1] >= 0:
            model.data["edge_bending_properties"][index, 0] = (
                modulus * float(length) / areas[tuple(sorted(map(int, edge[2:])))]
            )
