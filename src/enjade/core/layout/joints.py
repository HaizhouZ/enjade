"""Joint models, shared state and GPU constraint operators."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass
from enum import StrEnum

import numpy as np
from kCuteDSL.core import allow_host_comm

from enjade.core.layout.body_model import rotation


class JointKind(StrEnum):
    FIXED = "fixed"
    REVOLUTE = "revolute"
    PRISMATIC = "prismatic"
    BALL = "ball"


KINDS = {kind: value for value, kind in enumerate(JointKind)}


def skew(v: np.ndarray):
    x, y, z = v
    return np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]], dtype=float)


@dataclass
class JointModel:
    parent: int
    child: int
    kind: JointKind | str = JointKind.REVOLUTE
    parent_position: np.ndarray | Sequence[float] = (0.0, 0.0, 0.0)
    child_position: np.ndarray | Sequence[float] = (0.0, 0.0, 0.0)
    parent_quaternion: np.ndarray | Sequence[float] = (1.0, 0.0, 0.0, 0.0)
    child_quaternion: np.ndarray | Sequence[float] = (1.0, 0.0, 0.0, 0.0)
    length_scale: float = 0.1
    stiffness: float = 1e5
    warmstart: float = 0.95
    target: float = 0.0
    target_velocity: float = 0.0
    kp: float = 0.0
    kd: float = 0.0
    effort: float = 0.0
    collide_connected: bool = False
    name: str = "joint"
    # Select the initial turn of a revolute joint independently of its drive.
    initial_angle: float | None = None

    def __post_init__(self):
        if int(self.parent) != self.parent or int(self.child) != self.child:
            raise ValueError("Joint body IDs must be integers")
        self.parent, self.child = int(self.parent), int(self.child)
        self.kind = JointKind(self.kind)
        self.parent_position = (
            np.asarray(self.parent_position, np.float32).reshape(3).copy()
        )
        self.child_position = (
            np.asarray(self.child_position, np.float32).reshape(3).copy()
        )
        self.parent_quaternion = (
            np.asarray(self.parent_quaternion, np.float32).reshape(4).copy()
        )
        self.child_quaternion = (
            np.asarray(self.child_quaternion, np.float32).reshape(4).copy()
        )
        self.validate()

    def validate(self, bodies: Sequence[object] | None = None):
        if self.initial_angle is not None and (
            self.kind != JointKind.REVOLUTE or not np.isfinite(self.initial_angle)
        ):
            raise ValueError("An initial angle requires a finite revolute coordinate")
        if (
            self.kind not in KINDS
            or self.parent < -1
            or self.child < 0
            or self.parent == self.child
        ):
            raise ValueError("Invalid joint type or endpoints")
        if bodies is not None and max(self.parent, self.child) >= len(bodies):
            raise ValueError("Joint endpoint out of bounds")
        for p, q in (
            (self.parent_position, self.parent_quaternion),
            (self.child_position, self.child_quaternion),
        ):
            if (
                not np.isfinite(p).all()
                or not np.isfinite(q).all()
                or not np.isclose(np.linalg.norm(q), 1, atol=1e-6, rtol=0)
            ):
                raise ValueError(
                    "Joint frame needs finite position and unit quaternion"
                )
        values = (
            self.length_scale,
            self.stiffness,
            self.warmstart,
            self.target,
            self.target_velocity,
            self.kp,
            self.kd,
            self.effort,
        )
        if (
            not np.isfinite(values).all()
            or self.length_scale <= 0
            or self.stiffness <= 0
            or not 0 <= self.warmstart <= 1
            or min(self.kp, self.kd) < 0
        ):
            raise ValueError("Invalid joint constraint/drive coefficients")
        if self.kind in (JointKind.FIXED, JointKind.BALL) and any(
            (self.kp, self.kd, self.effort, self.target, self.target_velocity)
        ):
            raise ValueError("Scalar drives require revolute or prismatic joints")

    def rescale(self, scale: float):
        assert isinstance(self.parent_position, np.ndarray)
        self.parent_position *= scale
        assert isinstance(self.child_position, np.ndarray)
        self.child_position *= scale
        self.length_scale *= scale
        if self.kind == JointKind.PRISMATIC:
            self.target *= scale
            self.target_velocity *= scale
            self.effort *= scale
        elif self.kind == JointKind.REVOLUTE:
            self.kp *= scale**2
            self.kd *= scale**2
            self.effort *= scale**2

    def to_dict(self):
        with allow_host_comm(reason="Serialize joint metadata into the model archive"):
            return {
                k: v.tolist() if isinstance(v, np.ndarray) else v
                for k, v in asdict(self).items()
            }

    def joint_geometry(self, poses: np.ndarray):
        """Independent FP64 residual/Jacobian oracle, using world-left rotations."""
        points: list[np.ndarray] = []
        axes: list[np.ndarray] = []
        levers: list[np.ndarray] = []
        for body, position, quaternion in (
            (self.parent, self.parent_position, self.parent_quaternion),
            (self.child, self.child_position, self.child_quaternion),
        ):
            t, R = (
                (np.zeros(3), np.eye(3))
                if body < 0
                else (poses[body, :3], rotation(poses[body, 3:]))
            )
            lever = R @ position
            points.append(t + lever)
            levers.append(lever)
            axes.append(R @ rotation(quaternion))
        d = points[1] - points[0]
        C, J, g = np.zeros(12), np.zeros((12, 12)), np.zeros(12)

        def projected(axis: np.ndarray):
            return float(axis @ d), np.r_[
                -axis,
                np.cross(axis, d) - np.cross(levers[0], axis),
                axis,
                np.cross(levers[1], axis),
            ]

        if self.kind == JointKind.PRISMATIC:
            for k in range(2):
                C[k], J[k] = projected(axes[0][:, k])
        else:
            C[:3] = d
            J[:3, :3], J[:3, 3:6] = -np.eye(3), skew(levers[0])
            J[:3, 6:9], J[:3, 9:12] = np.eye(3), -skew(levers[1])
        columns = (
            (2,)
            if self.kind == JointKind.REVOLUTE
            else (() if self.kind == JointKind.BALL else range(3))
        )
        for k in columns:
            row = 3 + 3 * k
            C[row : row + 3] = self.length_scale * (axes[1][:, k] - axes[0][:, k])
            J[row : row + 3, 3:6] = self.length_scale * skew(axes[0][:, k])
            J[row : row + 3, 9:12] = -self.length_scale * skew(axes[1][:, k])
        q = 0.0
        if self.kind == JointKind.REVOLUTE:
            x, y = axes[0][:, 0] @ axes[1][:, 0], axes[0][:, 1] @ axes[1][:, 0]
            if x * x + y * y < 1e-10:
                raise ValueError("Singular revolute joint frame")
            g[9:12] = (
                x * np.cross(axes[1][:, 0], axes[0][:, 1])
                - y * np.cross(axes[1][:, 0], axes[0][:, 0])
            ) / (x * x + y * y)
            g[3:6] = -g[9:12]
            q = float(np.arctan2(y, x))
        elif self.kind == JointKind.PRISMATIC:
            q, g = projected(axes[0][:, 2])
        return C, J, q, g

    def affine_joint_residual(self, states: np.ndarray):
        """Explicit host diagnostic on exported affine state; never a solver step."""
        points: list[np.ndarray] = []
        frames: list[np.ndarray] = []
        for body, position, quaternion in (
            (self.parent, self.parent_position, self.parent_quaternion),
            (self.child, self.child_position, self.child_quaternion),
        ):
            translation, matrix = (
                (np.zeros(3), np.eye(3))
                if body < 0
                else (states[body, :3], states[body, 3:].reshape(3, 3).T)
            )
            points.append(translation + matrix @ position)
            frames.append(matrix @ rotation(quaternion))
        result = np.zeros(12)
        displacement = points[1] - points[0]
        if self.kind == JointKind.PRISMATIC:
            result[:2] = np.linalg.solve(frames[0], displacement)[:2]
        else:
            result[:3] = displacement
        columns = (
            (2,)
            if self.kind == JointKind.REVOLUTE
            else (() if self.kind == JointKind.BALL else range(3))
        )
        for column in columns:
            row = 3 + 3 * column
            result[row : row + 3] = self.length_scale * (
                frames[1][:, column] - frames[0][:, column]
            )
        return result
