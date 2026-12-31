"""Analytic collision geometry in a body's center-of-mass frame.


The local axis of a capsule/cylinder is z. Capsule half_length describes the
line segment, excluding the spherical caps. No rendering tessellation is used
by support or bounds. CPU methods are preparation/reference operations only.
"""

from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum

import numpy as np
from kCuteDSL.core import allow_host_comm
from numpy.typing import ArrayLike, NDArray

_norm: Callable[[NDArray[np.float64]], np.float64] = np.linalg.norm


class PrimitiveKind(str, Enum):
    SPHERE = "sphere"
    BOX = "box"
    CAPSULE = "capsule"
    CYLINDER = "cylinder"


# Round supports share the specialized rigid-only DAT row builder.
ROUND_PRIMITIVES = ("sphere", "capsule")


SHAPE_KINDS = {
    PrimitiveKind.SPHERE: 0,
    PrimitiveKind.BOX: 1,
    PrimitiveKind.CAPSULE: 2,
    PrimitiveKind.CYLINDER: 3,
}


@dataclass(init=False)
class Primitive:
    kind: PrimitiveKind
    size: NDArray[np.float32]
    translation: NDArray[np.float32]
    rotation: NDArray[np.float32]

    def __init__(
        self,
        kind: PrimitiveKind | str,
        size: ArrayLike,
        translation: ArrayLike | None = None,
        rotation: ArrayLike | None = None,
    ):
        self.translation = (
            np.zeros(3, dtype=np.float32)
            if translation is None
            else np.asarray(translation, np.float32).reshape(3).copy()
        )
        self.rotation = (
            np.eye(3, dtype=np.float32)
            if rotation is None
            else np.asarray(rotation, np.float32).reshape(3, 3).copy()
        )
        try:
            self.kind = PrimitiveKind(kind)
        except ValueError as exc:
            raise ValueError(
                "Primitive kind must be sphere, box, capsule or cylinder"
            ) from exc
        self.size = np.asarray(size, np.float32).reshape(-1).copy()
        self.validate()

    def validate(self):
        if self.kind not in SHAPE_KINDS:
            raise ValueError("Primitive kind must be sphere, box, capsule or cylinder")
        count = {
            PrimitiveKind.SPHERE: 1,
            PrimitiveKind.BOX: 3,
            PrimitiveKind.CAPSULE: 2,
            PrimitiveKind.CYLINDER: 2,
        }[self.kind]
        if self.size.shape != (count,) or not np.isfinite(self.size).all():
            raise ValueError("Invalid primitive dimensions")
        # A zero-length capsule is a sphere. A cylinder needs positive height.
        if np.any(self.size <= 0) and not (
            self.kind == PrimitiveKind.CAPSULE
            and self.size[0] > 0
            and self.size[1] == 0
        ):
            raise ValueError("Primitive dimensions must be positive")
        if (
            not np.isfinite(self.translation).all()
            or not np.isfinite(self.rotation).all()
        ):
            raise ValueError("Nonfinite primitive transform")
        r = self.rotation.astype(float)
        if not np.allclose(r.T @ r, np.eye(3), rtol=0, atol=2e-6) or not np.isclose(
            np.linalg.det(r), 1, rtol=0, atol=2e-6
        ):
            raise ValueError("Primitive transform must be a proper rigid rotation")

    @classmethod
    def sphere(
        cls,
        radius: float,
        *,
        translation: ArrayLike | None = None,
        rotation: ArrayLike | None = None,
    ) -> "Primitive":
        return cls(PrimitiveKind.SPHERE, [radius], translation, rotation)

    @classmethod
    def box(
        cls,
        half_extents: ArrayLike,
        *,
        translation: ArrayLike | None = None,
        rotation: ArrayLike | None = None,
    ) -> "Primitive":
        return cls(PrimitiveKind.BOX, half_extents, translation, rotation)

    @classmethod
    def capsule(
        cls,
        radius: float,
        half_length: float,
        *,
        translation: ArrayLike | None = None,
        rotation: ArrayLike | None = None,
    ) -> "Primitive":
        return cls(PrimitiveKind.CAPSULE, [radius, half_length], translation, rotation)

    @classmethod
    def cylinder(
        cls,
        radius: float,
        half_length: float,
        *,
        translation: ArrayLike | None = None,
        rotation: ArrayLike | None = None,
    ) -> "Primitive":
        return cls(PrimitiveKind.CYLINDER, [radius, half_length], translation, rotation)

    def plane_samples(self) -> int:
        match self.kind:
            case PrimitiveKind.SPHERE:
                return 1
            case PrimitiveKind.CAPSULE:
                return 2
            case PrimitiveKind.BOX | PrimitiveKind.CYLINDER:
                return 4

    def support(self, direction: ArrayLike) -> NDArray[np.float64]:
        """Return a maximizing point, with deterministic ties, in body coordinates."""
        d = np.asarray(direction, dtype=float)
        if d.shape != (3,) or not np.isfinite(d).all():
            raise ValueError("Support direction must be a finite vector")
        r = self.rotation.astype(float)
        local = r.T @ d
        size = self.size.astype(float)
        if self.kind == PrimitiveKind.BOX:
            point = np.where(local >= 0, size, -size)
        elif self.kind == PrimitiveKind.CYLINDER:
            length = _norm(local[:2])
            point = np.array([0.0, 0.0, size[1] if local[2] >= 0 else -size[1]])
            if length > 0:
                point[:2] = size[0] * local[:2] / length
        else:
            length = _norm(local)
            point = (
                size[0] * local / length if length > 0 else np.array([size[0], 0, 0])
            )
            if self.kind == PrimitiveKind.CAPSULE:
                point[2] += size[1] if local[2] >= 0 else -size[1]
        return self.translation.astype(float) + r @ point

    def bounds(self) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        axes = np.eye(3)
        return np.array([self.support(-d)[k] for k, d in enumerate(axes)]), np.array(
            [self.support(d)[k] for k, d in enumerate(axes)]
        )

    def radius_from_body_origin(self) -> np.float32:
        """Conservative radius for the complete shape's rigid rotation path."""
        t = self.rotation.astype(float).T @ self.translation.astype(float)
        size = self.size.astype(float)
        if self.kind == PrimitiveKind.SPHERE:
            radius = _norm(t) + size[0]
        elif self.kind == PrimitiveKind.BOX:
            radius = _norm(abs(t) + size)
        elif self.kind == PrimitiveKind.CAPSULE:
            radius = (
                _norm(np.array([t[0], t[1], abs(t[2]) + size[1]], dtype=np.float64))
                + size[0]
            )
        else:
            radius = np.hypot(_norm(t[:2]) + size[0], abs(t[2]) + size[1])
        # Allow for rounding in the stored FP32 rotation.
        radius *= 1 + 8 * np.finfo(np.float32).eps
        return np.nextafter(np.float32(radius), np.float32(np.inf))

    def transformed(self, rotation: ArrayLike, translation: ArrayLike) -> "Primitive":
        """Compose a rigid transform. Nonuniform scale must never distort a sphere."""
        r = np.asarray(rotation, float).reshape(3, 3)
        t = np.asarray(translation, float).reshape(3)
        return Primitive(
            self.kind, self.size, t + r @ self.translation, r @ self.rotation
        )

    def rescale(self, scale: float) -> None:
        if not np.isfinite(scale) or scale <= 0:
            raise ValueError("Length scale must be positive and finite")
        size = self.size.astype(float) * scale
        translation = self.translation.astype(float) * scale
        limit = np.finfo(np.float32).max
        if (
            not np.isfinite(size).all()
            or np.max(abs(size)) > limit
            or np.max(abs(translation)) > limit
        ):
            raise ValueError("Scaled primitive exceeds FP32 storage")
        previous_size, previous_translation = self.size, self.translation
        self.size = size.astype(np.float32)
        self.translation = translation.astype(np.float32)
        try:
            self.validate()
        except Exception:
            self.size, self.translation = previous_size, previous_translation
            raise

    def to_dict(self):
        with allow_host_comm(
            reason="Serialize analytic primitive parameters into the model archive"
        ):
            return {
                "kind": self.kind.value,
                "size": self.size.tolist(),
                "translation": self.translation.tolist(),
                "rotation": self.rotation.tolist(),
            }


@dataclass
class ConvexPolyhedron:
    vertices: NDArray[np.float32]
    faces: tuple[NDArray[np.int32], ...]

    def __post_init__(self):
        self.vertices = (
            np.asarray(self.vertices, dtype=np.float32).reshape(-1, 3).copy()
        )
        self.faces = tuple(
            np.asarray(f, dtype=np.int32).reshape(-1).copy() for f in self.faces
        )
        self.validate()

    def validate(self):
        v = self.vertices.astype(np.float32)
        if len(v) < 4 or not np.isfinite(v).all() or len(self.faces) < 4:
            raise ValueError(
                "A convex solid needs finite vertices and at least four faces"
            )
        scale = np.ptp(v, axis=0).max()
        if scale <= 0 or np.linalg.matrix_rank((v - v.mean(0)) / scale) != 3:
            raise ValueError("Convex collision requires a three-dimensional solid")
        x = (v - v.mean(0)) / scale
        directed: dict[tuple[int, int], int] = {}
        used: set[int] = set()
        for face in self.faces:
            if (
                len(face) < 3
                or len(np.unique(face)) != len(face)
                or np.any(face < 0)
                or np.any(face >= len(v))
            ):
                raise ValueError("Invalid convex polygon indices")
            p = x[face]
            relative = p - p.mean(0)
            normal = np.cross(relative, np.roll(relative, -1, axis=0)).sum(0)
            norm = np.linalg.norm(normal)
            if norm <= 1e-12:
                raise ValueError("Degenerate convex face")
            normal /= norm
            signed = (x - p[0]) @ normal
            if np.max(signed) > 2e-6 or np.max(abs(signed[face])) > 2e-6:
                raise ValueError(
                    "Faces must be outward, planar and bound a convex solid"
                )
                # Convex ordered boundary: reject folded/reordered polygon loops.
            for i in range(len(face)):
                a, b, c = p[i - 1], p[i], p[(i + 1) % len(face)]
                if np.dot(np.cross(b - a, c - b), normal) <= 1e-12:
                    raise ValueError(
                        "Polygon boundary must be strictly convex and ordered"
                    )
            for a, b in zip(face, np.roll(face, -1)):
                key = (int(a), int(b))
                directed[key] = directed.get(key, 0) + 1
            used.update(map(int, face))
        if used != set(range(len(v))) or any(
            count != 1 or directed.get((b, a)) != 1
            for (a, b), count in directed.items()
        ):
            raise ValueError(
                "Convex boundary must be a closed, consistently oriented manifold"
            )

    def plane_samples(self) -> int:
        return 4

    def support(self, direction: ArrayLike) -> int:
        """Reference support; lowest vertex ID breaks ties deterministically."""
        direction = np.asarray(direction, dtype=float)
        if direction.shape != (3,) or not np.isfinite(direction).all():
            raise ValueError("Support direction must be a finite 3-vector")
        return int(np.argmax(self.vertices @ direction))

    def transformed(
        self, matrix: ArrayLike, translation: ArrayLike
    ) -> "ConvexPolyhedron":
        matrix = np.asarray(matrix, dtype=np.float32).reshape(3, 3)
        translation = np.asarray(translation, dtype=np.float32).reshape(3)
        if not np.isfinite(matrix).all() or np.linalg.det(matrix) <= 0:
            raise ValueError("Convex transform must preserve orientation")
        return ConvexPolyhedron(self.vertices @ matrix.T + translation, self.faces)

    def rescale(self, scale: float) -> None:
        if not np.isfinite(scale) or scale <= 0:
            raise ValueError("Scale must be finite and positive")
        scaled = self.vertices * scale
        if not np.isfinite(scaled).all():
            raise ValueError("Scaled convex vertices overflow")
        self.vertices = scaled

    def to_dict(self):
        with allow_host_comm(
            reason="Serialize analytic primitive parameters into the model archive"
        ):
            return {
                "vertices": self.vertices.tolist(),
                "faces": [f.tolist() for f in self.faces],
            }
