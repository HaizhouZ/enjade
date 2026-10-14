"""Prepared convex geometry; no runtime asset processing."""

from dataclasses import dataclass
import numpy as np


@dataclass
class ConvexPolyhedron:
    vertices: np.ndarray
    faces: tuple

    def __post_init__(self):
        self.vertices = (
            np.asarray(self.vertices, dtype=np.float32).reshape(-1, 3).copy()
        )
        self.faces = tuple(
            np.asarray(f, dtype=np.int32).reshape(-1).copy() for f in self.faces
        )
        self.validate()

    def validate(self):
        v = self.vertices.astype(np.float64)
        if len(v) < 4 or not np.isfinite(v).all() or len(self.faces) < 4:
            raise ValueError(
                "A convex solid needs finite vertices and at least four faces"
            )
        scale = np.ptp(v, axis=0).max()
        if scale <= 0 or np.linalg.matrix_rank((v - v.mean(0)) / scale) != 3:
            raise ValueError("Convex collision requires a three-dimensional solid")
        x = (v - v.mean(0)) / scale
        directed = {}
        used = set()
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

    def support(self, direction):
        """Reference support; lowest vertex ID breaks ties deterministically."""
        direction = np.asarray(direction, dtype=np.float64)
        if direction.shape != (3,) or not np.isfinite(direction).all():
            raise ValueError("Support direction must be a finite 3-vector")
        return int(np.argmax(self.vertices.astype(np.float64) @ direction))

    def transformed(self, matrix, translation):
        matrix = np.asarray(matrix, dtype=np.float64).reshape(3, 3)
        translation = np.asarray(translation, dtype=np.float64).reshape(3)
        if not np.isfinite(matrix).all() or np.linalg.det(matrix) <= 0:
            raise ValueError("Convex transform must preserve orientation")
        return ConvexPolyhedron(self.vertices @ matrix.T + translation, self.faces)

    def rescale(self, scale):
        if not np.isfinite(scale) or scale <= 0:
            raise ValueError("Scale must be finite and positive")
        scaled = self.vertices * scale
        if not np.isfinite(scaled).all():
            raise ValueError("Scaled convex vertices overflow")
        self.vertices = scaled

    def to_dict(self):
        return dict(
            vertices=self.vertices.tolist(), faces=[f.tolist() for f in self.faces]
        )
