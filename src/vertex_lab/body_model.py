"""Rigid shape, mass and initial pose; geometry has no particle inertia.

Quaternions are scalar-first. Points and translation use the owning Model's
length unit, inertia uses kg * length_unit**2, angular velocity uses rad/s.
"""

from dataclasses import dataclass, field
import numpy as np


def rotation(quaternion):
    w, x, y, z = np.asarray(quaternion, dtype=np.float64)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ]
    )


@dataclass
class BodyModel:
    points: np.ndarray
    triangles: np.ndarray
    mass: float
    inertia: np.ndarray
    mode: str = "dynamic"
    translation: np.ndarray = field(default_factory=lambda: np.zeros(3))
    quaternion: np.ndarray = field(
        default_factory=lambda: np.array([1.0, 0.0, 0.0, 0.0])
    )
    velocity: np.ndarray = field(default_factory=lambda: np.zeros(3))
    angular_velocity: np.ndarray = field(default_factory=lambda: np.zeros(3))
    name: str = "body"

    def __post_init__(self):
        for key, shape in (
            ("points", (-1, 3)),
            ("inertia", (3, 3)),
            ("translation", (3,)),
            ("quaternion", (4,)),
            ("velocity", (3,)),
            ("angular_velocity", (3,)),
        ):
            setattr(
                self,
                key,
                np.asarray(getattr(self, key), np.float32).reshape(shape).copy(),
            )
        self.mass = float(self.mass)
        self.triangles = np.asarray(self.triangles, np.int32).reshape(-1, 3).copy()
        self.validate()

    def validate(self):
        if self.mode not in ("dynamic", "kinematic", "static"):
            raise ValueError("Body mode must be dynamic, kinematic or static")
        if not len(self.points) or not len(self.triangles):
            raise ValueError("Body needs a nonempty triangle surface")
        if not np.isfinite(self.mass) or self.mass <= 0:
            raise ValueError("Body mass must be finite and positive")
        for key in (
            "points",
            "inertia",
            "translation",
            "quaternion",
            "velocity",
            "angular_velocity",
        ):
            if not np.isfinite(getattr(self, key)).all():
                raise ValueError(f"Nonfinite body {key}")
        if not np.isclose(np.linalg.norm(self.quaternion), 1.0, rtol=0, atol=1e-6):
            raise ValueError("Body quaternion must have unit length")
        if np.any(self.triangles < 0) or np.any(self.triangles >= len(self.points)):
            raise ValueError("Body surface index out of bounds")
        if any(len(set(row)) != 3 for row in self.triangles):
            raise ValueError("Repeated vertex in body triangle")
        corners = self.points[self.triangles].astype(np.float64)
        area_vectors = np.cross(
            corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]
        )
        if np.any(np.linalg.norm(area_vectors, axis=1) == 0):
            raise ValueError("Degenerate body surface triangle")
        inertia = self.inertia.astype(np.float64)
        if not np.allclose(inertia, inertia.T, rtol=1e-6, atol=0):
            raise ValueError("Body inertia must be symmetric")
        moments = np.linalg.eigvalsh(inertia)
        if moments[0] <= 0 or moments[-1] > moments[:2].sum() * (1 + 1e-6):
            raise ValueError(
                "Body inertia must be positive and satisfy triangle inequalities"
            )

    def world_points(self):
        return (self.points @ rotation(self.quaternion).T + self.translation).astype(
            np.float32
        )

    def rescale(self, scale):
        self.points *= scale
        self.translation *= scale
        self.velocity *= scale
        self.inertia *= scale * scale

    def to_dict(self):
        return {
            k: v.tolist() if isinstance(v, np.ndarray) else v
            for k, v in vars(self).items()
        }
