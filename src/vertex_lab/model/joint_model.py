"""Maximal-coordinate joint inputs and CPU diagnostic geometry (not a solver)."""

from dataclasses import dataclass, field

import numpy as np

from vertex_lab.model.body_model import rotation

KINDS = {"fixed": 0, "revolute": 1, "prismatic": 2, "ball": 3}


def skew(v):
    x, y, z = v
    return np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]], dtype=float)


@dataclass
class JointModel:
    parent: int
    child: int
    kind: str = "revolute"
    parent_position: np.ndarray = field(default_factory=lambda: np.zeros(3))
    child_position: np.ndarray = field(default_factory=lambda: np.zeros(3))
    parent_quaternion: np.ndarray = field(
        default_factory=lambda: np.array([1.0, 0, 0, 0])
    )
    child_quaternion: np.ndarray = field(
        default_factory=lambda: np.array([1.0, 0, 0, 0])
    )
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

    def __post_init__(self):
        if int(self.parent) != self.parent or int(self.child) != self.child:
            raise ValueError("Joint body IDs must be integers")
        self.parent, self.child = int(self.parent), int(self.child)
        for prefix in ("parent", "child"):
            for suffix, size in (("position", 3), ("quaternion", 4)):
                key = prefix + "_" + suffix
                setattr(
                    self,
                    key,
                    np.asarray(getattr(self, key), np.float32).reshape(size).copy(),
                )
        self.validate()

    def validate(self, bodies=None):
        if (
            self.kind not in KINDS
            or self.parent < -1
            or self.child < 0
            or self.parent == self.child
        ):
            raise ValueError("Invalid joint type or endpoints")
        if bodies is not None and max(self.parent, self.child) >= len(bodies):
            raise ValueError("Joint endpoint out of bounds")
        for prefix in ("parent", "child"):
            p, q = (
                getattr(self, prefix + "_position"),
                getattr(self, prefix + "_quaternion"),
            )
            if (
                not np.isfinite(p).all()
                or not np.isfinite(q).all()
                or not np.isclose(np.linalg.norm(q), 1, atol=1e-6, rtol=0)
            ):
                raise ValueError(
                    "Joint frame needs finite position and unit quaternion"
                )
        values = [
            getattr(self, k)
            for k in (
                "length_scale",
                "stiffness",
                "warmstart",
                "target",
                "target_velocity",
                "kp",
                "kd",
                "effort",
            )
        ]
        if (
            not np.isfinite(values).all()
            or self.length_scale <= 0
            or self.stiffness <= 0
            or not 0 <= self.warmstart <= 1
            or min(self.kp, self.kd) < 0
        ):
            raise ValueError("Invalid joint constraint/drive coefficients")
        if self.kind in ("fixed", "ball") and any(
            (self.kp, self.kd, self.effort, self.target, self.target_velocity)
        ):
            raise ValueError("Scalar drives require revolute or prismatic joints")

    def rescale(self, scale):
        self.parent_position *= scale
        self.child_position *= scale
        self.length_scale *= scale
        if self.kind == "prismatic":
            self.target *= scale
            self.target_velocity *= scale
            self.effort *= scale
        elif self.kind == "revolute":
            self.kp *= scale**2
            self.kd *= scale**2
            self.effort *= scale**2

    def to_dict(self):
        return {
            k: v.tolist() if isinstance(v, np.ndarray) else v
            for k, v in vars(self).items()
        }


def joint_geometry(joint, poses):
    """Independent FP64 residual/Jacobian oracle, using world-left rotations."""
    points, axes, levers = [], [], []
    for prefix, body in (("parent", joint.parent), ("child", joint.child)):
        t, R = (
            (np.zeros(3), np.eye(3))
            if body < 0
            else (poses[body, :3], rotation(poses[body, 3:]))
        )
        lever = R @ getattr(joint, prefix + "_position")
        points.append(t + lever)
        levers.append(lever)
        axes.append(R @ rotation(getattr(joint, prefix + "_quaternion")))
    d = points[1] - points[0]
    C, J, g = np.zeros(12), np.zeros((12, 12)), np.zeros(12)

    def projected(axis):
        return float(axis @ d), np.r_[
            -axis,
            np.cross(axis, d) - np.cross(levers[0], axis),
            axis,
            np.cross(levers[1], axis),
        ]

    if joint.kind == "prismatic":
        for k in range(2):
            C[k], J[k] = projected(axes[0][:, k])
    else:
        C[:3] = d
        J[:3, :3], J[:3, 3:6] = -np.eye(3), skew(levers[0])
        J[:3, 6:9], J[:3, 9:12] = np.eye(3), -skew(levers[1])
    columns = (
        (2,) if joint.kind == "revolute" else (() if joint.kind == "ball" else range(3))
    )
    for k in columns:
        row = 3 + 3 * k
        C[row : row + 3] = joint.length_scale * (axes[1][:, k] - axes[0][:, k])
        J[row : row + 3, 3:6] = joint.length_scale * skew(axes[0][:, k])
        J[row : row + 3, 9:12] = -joint.length_scale * skew(axes[1][:, k])
    q = 0.0
    if joint.kind == "revolute":
        x, y = axes[0][:, 0] @ axes[1][:, 0], axes[0][:, 1] @ axes[1][:, 0]
        if x * x + y * y < 1e-10:
            raise ValueError("Singular revolute joint frame")
        g[9:12] = (
            x * np.cross(axes[1][:, 0], axes[0][:, 1])
            - y * np.cross(axes[1][:, 0], axes[0][:, 0])
        ) / (x * x + y * y)
        g[3:6] = -g[9:12]
        q = float(np.arctan2(y, x))
    elif joint.kind == "prismatic":
        q, g = projected(axes[0][:, 2])
    return C, J, q, g
