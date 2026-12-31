"""Discrete Cosserat rod with independent nodal frames (SI, host geometry and diagnostics).

A segment uses the geodesic midpoint frame for shear/extension and the
relative rotation logarithm for bending/twist. Left increments are world
vectors. See docs/math/cosserat.md for conventions and limitations.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

import numpy as np
import numpy.typing as npt

if TYPE_CHECKING:

    class RotationValue(Protocol):
        def as_matrix(self) -> npt.NDArray[np.float64]: ...
        def as_rotvec(self) -> npt.NDArray[np.float64]: ...

    class RotationFactory(Protocol):
        def from_rotvec(
            self, value: np.ndarray[tuple[int, int], np.dtype[np.float64]], /
        ) -> RotationValue: ...
        def from_matrix(
            self, value: np.ndarray[tuple[int, int, int], np.dtype[np.float64]], /
        ) -> RotationValue: ...


def _exp(
    v: npt.NDArray[np.float64], factory: RotationFactory
) -> npt.NDArray[np.float64]:
    return factory.from_rotvec(v.reshape(-1, 3)).as_matrix()


def _log(
    R: npt.NDArray[np.float64], factory: RotationFactory
) -> npt.NDArray[np.float64]:
    return factory.from_matrix(R.reshape(-1, 3, 3)).as_rotvec()


def _apply(
    A: npt.NDArray[np.float64], b: npt.NDArray[np.float64]
) -> npt.NDArray[np.float64]:
    return (A @ b[..., None])[..., 0]


def _T(A: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    return A.swapaxes(-1, -2)


def reference_frames(
    line: npt.NDArray[np.float64], *, tolerance: float = 1e-7
) -> npt.NDArray[np.float64]:
    tangent = np.diff(line, axis=0)
    tangent /= np.linalg.norm(tangent, axis=1, keepdims=True)
    axis = np.vstack([tangent[0], tangent[:-1] + tangent[1:], tangent[-1]])
    norm = np.linalg.norm(axis, axis=1)
    if (norm < tolerance).any():
        raise ValueError("Adjacent rod edges reverse direction")
    axis /= norm[:, None]
    t = axis[0]
    u: npt.NDArray[np.float64] = np.eye(3)[np.argmin(abs(t))]
    frames: list[npt.NDArray[np.float64]] = []
    for z in axis:
        # Parallel transport by the minimal rotation carrying t to z.
        if 1 + t @ z < 1e-8:
            raise ValueError("Ambiguous section orientation")
        u = u - (u @ z) * (t + z) / (1 + t @ z)
        u -= z * (u @ z)
        u /= np.linalg.norm(u)
        frames.append(
            np.asarray(np.column_stack((u, np.cross(z, u), z)), dtype=np.float64)
        )
        t = z
    return np.array(frames)


def _strain(
    x: npt.NDArray[np.float64],
    R: npt.NDArray[np.float64],
    length: npt.NDArray[np.float64],
) -> npt.NDArray[np.float64]:
    """Compute section strains for rest geometry and diagnostics."""
    from scipy.spatial.transform import Rotation

    left = R[:-1]
    phi = _log(_T(left) @ R[1:], Rotation)
    if np.any(np.linalg.norm(phi, axis=1) >= np.pi - 1e-7):
        raise ValueError("Relative section rotation reached pi. Refine the rod.")
    half = _exp(0.5 * phi, Rotation)
    mid_t = _T(left @ half)
    e = np.diff(x, axis=0)
    return np.column_stack((_apply(mid_t, e), phi)) / length[:, None]


def ring_coordinates(
    k: int, radius: float | npt.NDArray[np.float64]
) -> npt.NDArray[np.float64]:
    theta = np.arange(k) * (2 * np.pi / k)
    return np.column_stack((np.cos(theta), np.sin(theta), np.zeros(k))) * np.asarray(
        radius
    ).reshape(-1, 1, 1)


def finite_vectors(
    value: npt.ArrayLike, shape: tuple[int, ...]
) -> npt.NDArray[np.float64]:
    a = np.broadcast_to(np.asarray(value, dtype=float), shape)
    if not np.isfinite(a).all():
        raise ValueError("Nonfinite rod load or acceleration")
    return a


@dataclass(frozen=True, kw_only=True)
class CosseratMaterial:
    """Solid circular section. Optional plastic limits use m^-1 for rotations."""

    radius: float = 0.004
    young: float = 2e6
    shear: float = 7.5e5
    density: float = 750.0
    shear_factor: float = 0.9
    yield_strain: float | None = None
    yield_curvature: float | None = None
    yield_twist: float | None = None

    def __post_init__(self):
        for key, v in vars(self).items():
            if key.startswith("yield_") and v is None:
                continue
            if not np.isfinite(v) or v <= 0:
                raise ValueError(f"{key} must be positive and finite")


class CosseratRod:
    """One world. R[i] maps local section axes to world space, with axis 2 axial."""

    material: CosseratMaterial
    _initial: tuple[
        npt.NDArray[np.float64], npt.NDArray[np.float64], npt.NDArray[np.float64]
    ]
    length: npt.NDArray[np.float64]
    mass: npt.NDArray[np.float64]
    inertia: npt.NDArray[np.float64]
    stiffness: npt.NDArray[np.float64]
    pinned: npt.NDArray[np.bool_]
    x: npt.NDArray[np.float64]
    R: npt.NDArray[np.float64]
    v: npt.NDArray[np.float64]
    omega: npt.NDArray[np.float64]
    rest: npt.NDArray[np.float64]

    def __init__(
        self,
        centerline: npt.ArrayLike,
        *,
        material: CosseratMaterial | None = None,
        pinned: npt.ArrayLike = (),
        frames: npt.ArrayLike | None = None,
    ) -> None:
        x = np.array(centerline, dtype=float, copy=True)
        if x.ndim != 2 or x.shape[1] != 3 or len(x) < 2 or not np.isfinite(x).all():
            raise ValueError("Expected at least two finite 3D positions")
        self.length = np.linalg.norm(np.diff(x, axis=0), axis=1)
        if np.any(self.length < 1e-10):
            raise ValueError("Repeated rod node")
        R = (
            reference_frames(x)
            if frames is None
            else np.array(frames, dtype=float, copy=True)
        )
        if (
            R.shape != (len(x), 3, 3)
            or not np.allclose(_T(R) @ R, np.eye(3), atol=1e-7)
            or not np.allclose(np.linalg.det(R), 1)
        ):
            raise ValueError("Expected a proper orthonormal frame per node")
        ids = np.asarray(pinned)
        if ids.ndim != 1 or (
            ids.size
            and (ids.dtype.kind not in "iu" or ids.min() < 0 or ids.max() >= len(x))
        ):
            raise ValueError("Invalid pinned sections")
        self.pinned = np.zeros(len(x), bool)
        self.pinned[ids.astype(int)] = True
        self.material = m = material or CosseratMaterial()
        A = np.pi * m.radius**2
        I = A * m.radius**2 / 4
        GA = m.shear_factor * m.shear * A
        self.stiffness = np.array(
            [GA, GA, m.young * A, m.young * I, m.young * I, 2 * m.shear * I]
        )
        self._distribute_mass()
        self._initial = x, R, _strain(x, R, self.length)
        self.reset()

    def _distribute_mass(self) -> None:
        m = self.material
        area = np.pi * m.radius**2
        self.mass = (
            0.5 * m.density * area * (np.r_[self.length, 0] + np.r_[0, self.length])
        )
        self.inertia = (
            self.mass[:, None] * (m.radius**2 / 4) * np.array([1.0, 1.0, 2.0])
        )

    @property
    def section_count(self) -> int:
        return len(self.mass)

    def store_initial_state(self) -> None:
        self._initial = self.x.copy(), self.R.copy(), self.rest.copy()

    def reset(self) -> None:
        self.x, rotation, self.rest = (a.copy() for a in self._initial)
        for field_name in ("R",):
            setattr(self, field_name, rotation)
        self.v = np.zeros_like(self.x)
        self.omega = np.zeros_like(self.x)

    def strain(self) -> npt.NDArray[np.float64]:
        """Elastic shear x/y, extension, curvature x/y and twist density."""
        return _strain(self.x, self.R, self.length) - self.rest

    def energy(self) -> float:
        return float(
            0.5 * np.sum(self.length[:, None] * self.stiffness * self.strain() ** 2)
        )
