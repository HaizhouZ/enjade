from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

if TYPE_CHECKING:
    from enjade.core.layout.body_model import BodyModel
    from enjade.core.layout.primitive import Primitive


def _primitive_surface(
    shape: Primitive, spacing: float
) -> tuple[NDArray[np.float64], NDArray[np.int64]]:
    """Triangulate local supports. Bound the chord error by refining with the grid."""
    if shape.kind == "box":
        points = (2 * np.indices((2, 2, 2)).reshape(3, -1).T - 1) * shape.size
        faces = np.array(
            [
                [0, 1, 3],
                [0, 3, 2],
                [4, 6, 7],
                [4, 7, 5],
                [0, 4, 5],
                [0, 5, 1],
                [2, 3, 7],
                [2, 7, 6],
                [0, 2, 6],
                [0, 6, 4],
                [1, 5, 7],
                [1, 7, 3],
            ]
        )
    else:
        radius = shape.size[0]
        half = shape.size[1] if len(shape.size) > 1 else 0.0
        count = 4 * max(4, int(np.ceil(np.pi * np.sqrt(radius / spacing))))
        angle = np.arange(count) * (2 * np.pi / count)
        circle = np.stack((np.cos(angle), np.sin(angle)), axis=1)
        rings: list[NDArray[np.float64]] = []
        rounded = shape.kind != "cylinder"
        for sign in (-1, 1):
            for k in range(count // 4 if rounded else 1):
                if k == 0 and not half and sign < 0:
                    continue
                z = half + radius * np.sin(angle[k])
                rings.append(
                    np.c_[radius * np.cos(angle[k]) * circle, np.full(count, sign * z)]
                )
        pole = half + (radius if rounded else 0.0)

        def ring_height(ring: NDArray[np.float64]) -> np.float64:
            return ring[0, 2]

        points = np.vstack(
            [*sorted(rings, key=ring_height), [[0, 0, -pole], [0, 0, pole]]]
        )
        last = len(points) - 2
        a = np.arange(last - count)
        b = a + 1 - count * ((a + 1) % count == 0)
        u = np.arange(count)
        v = (u + 1) % count
        faces = np.vstack(
            (
                np.c_[a, b, b + count],
                np.c_[a, b + count, a + count],
                np.c_[v, u, np.full(count, last)],
                np.c_[u + last - count, v + last - count, np.full(count, last + 1)],
            )
        )
    return points @ shape.rotation.T + shape.translation, faces


def body_surfaces(
    bodies: Sequence[BodyModel],
    spacing: float,
    *,
    offset: int = 0,
    planes: Sequence[NDArray[np.float32] | NDArray[np.float64]] = (),
) -> tuple[NDArray[np.float32], NDArray[np.int32], NDArray[np.int32]]:
    """Pack fixed local quadrature geometry for grid pressure and fluid walls."""
    points: list[NDArray[np.float32] | NDArray[np.float64]] = []
    owners: list[NDArray[np.int32]] = []
    faces: list[NDArray[np.int32]] = []

    def append(
        vertices: NDArray[np.float32] | NDArray[np.float64],
        triangles: Sequence[Sequence[int]] | NDArray[np.int32] | NDArray[np.int64],
        owner: int,
    ) -> None:
        nonlocal offset
        points.append(vertices)
        owners.append(np.full(len(vertices), owner, np.int32))
        faces.append(np.asarray(triangles, np.int32) + offset)
        offset += len(vertices)

    for i, body in enumerate(bodies):
        for shape in body.primitives:
            vertices, triangles = _primitive_surface(shape, spacing)
            append(vertices, triangles, i)
        for part in body.convex_parts:
            append(
                part.vertices,
                [
                    (f[0], f[j], f[j + 1])
                    for f in part.faces
                    for j in range(1, len(f) - 1)
                ],
                i,
            )
    for plane_vertices in planes:
        append(plane_vertices, [[0, 1, 2], [0, 2, 3]], -1)
    if not points:
        return (
            np.empty((0, 3), np.float32),
            np.empty(0, np.int32),
            np.empty((0, 3), np.int32),
        )
    return np.vstack(points, dtype=np.float32), np.concatenate(owners), np.vstack(faces)
