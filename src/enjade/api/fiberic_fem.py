"""FibericFEM shells, folded panels and a triangular section rod."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, TypedDict, Unpack

from numpy.typing import ArrayLike

if TYPE_CHECKING:
    from enjade.api.materials import Plasticity


import numpy as np

from enjade.api.materials import ShellMaterial
from enjade.backend import runtime as gpu
from enjade.core.contracts import setting_value


class _BoxOptions(TypedDict, total=False):
    position: tuple[float, float, float]
    pin_where: Callable[[np.ndarray, np.ndarray, np.ndarray], ArrayLike] | None
    pinned_vertices: ArrayLike
    scores: tuple[tuple[int, int, float], ...]
    plasticity: Plasticity | None
    omit_nonmanifold_hinges: bool
    prescribed_collider: bool


@dataclass(frozen=True, kw_only=True)
class FibericFEM(ShellMaterial):
    """FEM shell with two orthogonal reinforcement directions and moduli in Pa."""

    longitudinal: float = 5e6
    transverse: float = 1e6

    def __post_init__(self):
        super().__post_init__()
        if not all(
            np.isfinite(k) and k >= 0 for k in (self.longitudinal, self.transverse)
        ):
            raise ValueError("Fiber moduli must be finite and nonnegative")

    def box(
        self,
        size: ArrayLike,
        *,
        origin: ArrayLike = (0, 0, 0),
        divisions: int = 4,
        closed: bool = False,
        **kwargs: Unpack[_BoxOptions],
    ):
        """Return a ClothCfg for a welded carton, open at +Z by default."""
        size = np.asarray(size, dtype=float)
        origin = np.asarray(origin, dtype=float)
        if (
            size.shape != (3,)
            or not np.all(np.isfinite(size) & (size > 0))
            or origin.shape != (3,)
        ):
            raise ValueError("Expected positive xyz size and xyz origin")
        setting_value(divisions, int, "Expected positive subdivisions")
        if divisions < 1:
            raise ValueError("Expected positive subdivisions")
        n = divisions
        # Opposite sides swap panel axes to preserve outward winding.
        i, j = np.indices((n, n)).reshape(2, -1, 1)
        u, v = i + [0, 1, 1, 0], j + [0, 0, 1, 1]
        panels: list[np.ndarray] = []
        warp: list[int] = []
        for normal in range(3):
            for side in (0, n):
                if normal == 2 and side and not closed:
                    continue
                a, b = (u, v) if side else (v, u)
                xyz = np.stack((np.full_like(u, side), a, b), axis=-1)
                panels.append(np.roll(xyz, normal, axis=-1))
                warp.append(0 if normal == 2 else 2)
        # Weld seams in first-appearance order so pins and score IDs stay stable.
        keys = np.concatenate(panels).reshape(-1, 3)
        _, first, index = np.unique(
            keys, axis=0, return_index=True, return_inverse=True
        )
        order = first.argsort()
        vertices = origin + keys[first[order]] * (size / n)
        quads = order.argsort()[index.reshape(-1, 4)]
        triangles = quads[:, [0, 1, 2, 0, 2, 3]].reshape(-1, 3)
        directions = np.repeat(np.eye(3)[warp], 2 * n * n, axis=0)
        from enjade.api.scene import ClothCfg, TriangleMeshCfg

        return ClothCfg(
            geometry=TriangleMeshCfg(vertices=vertices, faces=triangles),
            material=self,
            direction=directions,
            **kwargs,
        )


@dataclass(frozen=True, kw_only=True)
class RodMaterial:
    """Compliant cross-section rod with axial fibers and a shear-bearing skin.

    A centerline sample owns three material points. Their centroid and two
    section edges define a discrete frame. Relative rotations stretch opposite
    fibers in bending and shear the side panels in twist.
    """

    radius: float = 0.004
    young: float = 2e6
    shear: float = 2e5
    density: float = 750.0

    def __post_init__(self):
        if not all(
            np.isfinite(k) and k > 0
            for k in (self.radius, self.young, self.shear, self.density)
        ):
            raise ValueError(
                "Rod radius, density and moduli must be finite and positive"
            )
        if self.young < 2 * self.shear:
            raise ValueError("The rod matrix requires young >= 2 * shear")

    @staticmethod
    def centerline(vertices: ArrayLike | gpu.Tensor):
        """Recover centerline positions from vertices in public order."""
        points: np.ndarray = gpu.host_array(vertices)
        return points.reshape(-1, 3, 3).mean(axis=1)
