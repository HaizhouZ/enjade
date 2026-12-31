"""Rigid shape, mass and initial pose; geometry has no particle inertia.

Quaternions are scalar-first. Points and translation use the owning Model's
length unit, inertia uses kg * length_unit**2, angular velocity uses rad/s.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from enum import IntEnum, StrEnum
from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt
from kCuteDSL.core import allow_host_comm

if TYPE_CHECKING:
    from enjade.core.layout.primitive import ConvexPolyhedron, Primitive


class BodyMode(StrEnum):
    DYNAMIC = "dynamic"
    KINEMATIC = "kinematic"
    STATIC = "static"


class CollisionFaces(IntEnum):
    AUTO = -1


def rotation(
    quaternion: npt.ArrayLike,
    *,
    dtype: type[np.float32 | np.float64] = np.float32,
    normalize: bool = False,
) -> np.ndarray[tuple[int, int], np.dtype[np.float32 | np.float64]]:
    q = np.asarray(quaternion, dtype=dtype)
    if normalize:
        q = q / np.linalg.norm(q)
    w, x, y, z = q
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ],
        dtype=dtype,
    )


def pose_axes(poses: np.ndarray):
    """Accepted rigid rotations or the full affine maps, without orthogonalization."""
    if poses.shape[1] == 12:
        return poses[:, 3:].reshape(-1, 3, 3).transpose(0, 2, 1)
    return np.stack([rotation(p[3:]) for p in poses])


@dataclass
class BodyModel:
    points: npt.NDArray[np.float32]
    triangles: np.ndarray
    mass: float
    inertia: npt.NDArray[np.float32 | np.float64]
    mode: BodyMode | str = BodyMode.DYNAMIC
    translation: npt.NDArray[np.float32 | np.float64] | tuple[float, float, float] = (
        0.0,
        0.0,
        0.0,
    )
    quaternion: np.ndarray | tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0)
    velocity: np.ndarray | tuple[float, float, float] = (0.0, 0.0, 0.0)
    angular_velocity: np.ndarray | tuple[float, float, float] = (0.0, 0.0, 0.0)
    name: str = "body"
    convex_parts: tuple[ConvexPolyhedron, ...] = ()
    primitives: tuple[Primitive, ...] = ()
    collision_faces: np.ndarray | tuple[int, ...] | CollisionFaces = CollisionFaces.AUTO
    orthogonality_energy: float = 1e5
    soft_contact_width: float = 0.0

    def __post_init__(self):
        try:
            self.mode = BodyMode(self.mode)
        except ValueError as exc:
            raise ValueError("Body mode must be dynamic, kinematic or static") from exc
        self.points = np.asarray(self.points, np.float32).reshape(-1, 3).copy()
        self.inertia = np.asarray(self.inertia, np.float32).reshape(3, 3).copy()
        self.translation = np.array(self.translation, np.float32).reshape(3)
        self.quaternion = np.array(self.quaternion, np.float32).reshape(4)
        self.velocity = np.array(self.velocity, np.float32).reshape(3)
        self.angular_velocity = np.array(self.angular_velocity, np.float32).reshape(3)
        self.mass = float(self.mass)
        self.orthogonality_energy = float(self.orthogonality_energy)
        self.triangles = np.asarray(self.triangles, np.int32).reshape(-1, 3).copy()
        from enjade.core.layout.primitive import ConvexPolyhedron

        self.convex_parts = tuple(
            ConvexPolyhedron(part.vertices, part.faces) for part in self.convex_parts
        )
        from enjade.core.layout.primitive import Primitive

        self.primitives = tuple(
            Primitive(part.kind, part.size, part.translation, part.rotation)
            for part in self.primitives
        )
        if isinstance(self.collision_faces, int):
            self.collision_faces = CollisionFaces(self.collision_faces)
        else:
            self.collision_faces = (
                np.asarray(self.collision_faces, np.int32).reshape(-1).copy()
            )
        self.validate()

    def validate(self):
        for part in self.collision_shapes:
            part.validate()
        if isinstance(self.collision_faces, np.ndarray) and (
            np.any(self.collision_faces < 0)
            or np.any(self.collision_faces >= len(self.triangles))
        ):
            raise ValueError("Collision face index out of bounds")
        if self.mode not in (BodyMode.DYNAMIC, BodyMode.KINEMATIC, BodyMode.STATIC):
            raise ValueError("Body mode must be dynamic, kinematic or static")
        if not self.collision_shapes and (
            bool(len(self.points)) != bool(len(self.triangles))
        ):
            raise ValueError(
                "Body surface must have both points and triangles, or neither"
            )
        if not np.isfinite(self.mass) or self.mass <= 0:
            raise ValueError("Body mass must be finite and positive")
        if not np.isfinite(self.soft_contact_width) or self.soft_contact_width < 0:
            raise ValueError("soft_contact_width must be finite and nonnegative")
        if not np.isfinite(self.orthogonality_energy) or self.orthogonality_energy <= 0:
            raise ValueError("Body orthogonality energy must be finite and positive")
        for key, value in (
            ("points", self.points),
            ("inertia", self.inertia),
            ("translation", self.translation),
            ("quaternion", self.quaternion),
            ("velocity", self.velocity),
            ("angular_velocity", self.angular_velocity),
        ):
            if not np.isfinite(np.asarray(value)).all():
                raise ValueError(f"Nonfinite body {key}")
        if not np.isclose(np.linalg.norm(self.quaternion), 1.0, rtol=0, atol=1e-6):
            raise ValueError("Body quaternion must have unit length")
        if np.any(self.triangles < 0) or np.any(self.triangles >= len(self.points)):
            raise ValueError("Body surface index out of bounds")
        if any(len(set(row)) != 3 for row in self.triangles):
            raise ValueError("Repeated vertex in body triangle")
        corners = self.points[self.triangles].astype(np.float32)
        area_vectors = np.cross(
            corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]
        )
        if np.any(np.linalg.norm(area_vectors, axis=1) == 0):
            raise ValueError("Degenerate body surface triangle")
        inertia = self.inertia.astype(np.float32)
        if not np.allclose(inertia, inertia.T, rtol=1e-6, atol=0):
            raise ValueError("Body inertia must be symmetric")
        moments = np.linalg.eigvalsh(inertia)
        if moments[0] <= 0 or moments[-1] > moments[:2].sum() * (1 + 1e-6):
            raise ValueError(
                "Body inertia must be positive and satisfy triangle inequalities"
            )

    @property
    def collision_shapes(self):
        """Analytic proxy order shared by preparation, contact and DAT."""
        return (*self.primitives, *self.convex_parts)

    @property
    def collision_surface(self):
        if isinstance(self.collision_faces, np.ndarray):
            return self.triangles[self.collision_faces]
        return self.triangles[:0] if self.collision_shapes else self.triangles

    def world_points(self):
        return (self.points @ rotation(self.quaternion).T + self.translation).astype(
            np.float32
        )

    @property
    def has_nonround_geometry(self) -> bool:
        """Mesh, convex or non-round primitive routes rule out sphere/capsule kernels."""
        from enjade.core.layout.primitive import ROUND_PRIMITIVES

        return bool(
            self.convex_parts
            or len(self.collision_surface)
            or any(shape.kind not in ROUND_PRIMITIVES for shape in self.primitives)
        )

    @property
    def analytic_only(self):
        return (
            bool(self.primitives)
            and not self.convex_parts
            and not len(self.collision_surface)
        )

    @property
    def slot_count(self) -> int:
        if self.analytic_only:
            return sum(shape.plane_samples() for shape in self.primitives)
        return len(self.points)

    @property
    def solver_coordinates(self) -> npt.NDArray[np.float32 | np.float64]:
        """Local coordinates in the solver's shared plane/contact index space."""
        from enjade.core.layout.primitive import PrimitiveKind

        if not self.analytic_only:
            return self.points
        # Contact locations are computed from the pose and support map. For
        # motion bounds use the sphere center or the capsule's axis endpoints.
        rows: list[npt.NDArray[np.float32]] = []
        for shape in self.primitives:
            center = shape.translation
            if shape.kind == PrimitiveKind.CAPSULE:
                axis = shape.rotation[:, 2] * shape.size[1]
                rows.extend((center - axis, center + axis))
            else:
                rows.extend([center] * shape.plane_samples())
        return np.asarray(rows, dtype=np.float32)

    def prepare_geometry(self):
        if self.analytic_only:
            self.points = np.empty((0, 3), np.float32)
            self.triangles = np.empty((0, 3), np.int32)
            return

        from enjade.backend import runtime as gpu
        from enjade.backend.aot.dispatch import core_kernels
        from enjade.core import prepare as device
        from enjade.core.layout.mesh import tensor

        count = sum(shape.plane_samples() for shape in self.collision_shapes)
        mask = gpu.ones(len(self.points), dtype=gpu.int32)
        triangles = tensor(self.collision_surface, gpu.int32)
        if len(triangles):
            core_kernels().layout.mesh_init.kernel.shape_routes_mark(
                triangles.as_cute(1),
                mask.as_cute(0),
                gpu.current_stream().native_handle,
            )
        with allow_host_comm(
            reason="Determine packed body geometry size before allocation"
        ):
            available = int(device.scan(mask)[-1:].numpy()[0]) if len(mask) else 0
        if count > available:
            self.points = np.pad(self.points, ((0, count - available), (0, 0)))

    def device_points(self):
        from enjade.backend import runtime as gpu
        from enjade.backend.aot.dispatch import core_kernels
        from enjade.core.layout.mesh import tensor

        points = tensor(self.solver_coordinates, gpu.float32)
        result = gpu.empty_like(points)
        if not len(points):
            return result
        pose = tensor([*self.translation, *self.quaternion], gpu.float32)

        core_kernels().layout.mesh_init.kernel.body_points(
            points.as_cute(1),
            pose.as_cute(0),
            result.as_cute(1),
            gpu.current_stream().native_handle,
        )
        return result

    def rescale(self, scale: float):
        self.soft_contact_width *= scale
        self.points *= scale
        assert isinstance(self.translation, np.ndarray) and isinstance(
            self.velocity, np.ndarray
        )
        self.translation *= scale
        self.velocity *= scale
        self.inertia *= scale * scale
        self.orthogonality_energy *= scale * scale
        for part in self.convex_parts:
            part.rescale(scale)
        for part in self.primitives:
            part.rescale(scale)

    def to_dict(self) -> dict[str, object]:
        with allow_host_comm(reason="Serialize body geometry into the model archive"):
            data = {
                k: v.tolist() if isinstance(v, np.ndarray) else v
                for k, v in asdict(self).items()
            }
        data["convex_parts"] = [part.to_dict() for part in self.convex_parts]
        data["primitives"] = [part.to_dict() for part in self.primitives]
        return data
