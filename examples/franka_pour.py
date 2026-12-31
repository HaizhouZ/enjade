"""Kinematically controlled Franka pouring scene for ST-FLIP between hollow rigid cups (SI)."""

import sys
from pathlib import Path
from typing import TypedDict

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "examples")]
import franka_cloth as fixture
import numpy as np
import numpy.typing as npt
import trimesh
from scipy.spatial.transform import Rotation

from enjade import BodyModel, JointModel, SceneCfg, URDFCfg
from enjade.core.layout.body_model import rotation


def quat(matrix):
    q = Rotation.from_matrix(matrix).as_quat()
    return q[[3, 0, 1, 2]]


def fk(robot, angles):
    poses = {
        0: (
            rotation(robot.bodies[0].quaternion),
            robot.bodies[0].translation.astype(float),
        )
    }
    for j, a in zip(robot.joints[:7], angles):
        r, t = poses[j.parent]
        rc = (
            r
            @ rotation(j.parent_quaternion)
            @ Rotation.from_rotvec([0, 0, a]).as_matrix()
            @ rotation(j.child_quaternion).T
        )
        poses[j.child] = (rc, t + r @ j.parent_position - rc @ j.child_position)
    return poses[7]


def body_targets(bodies, joints, ref):
    """Forward kinematics in body COM frames, including the established grasp."""
    poses = [(rotation(b.quaternion), b.translation.astype(float)) for b in bodies]
    for i, j in enumerate(joints):
        r, t = poses[j.parent]
        frame = r @ rotation(j.parent_quaternion)
        angle = ref[i] if i < len(ref) else 0.0
        turn = (
            Rotation.from_rotvec([0, 0, angle]).as_matrix()
            if j.kind == "revolute"
            else np.eye(3)
        )
        rc = frame @ turn @ rotation(j.child_quaternion).T
        tc = t + r @ j.parent_position - rc @ j.child_position
        if j.kind == "prismatic":
            tc += frame[:, 2] * angle
        poses[j.child] = (rc, tc)
    return np.array([np.r_[t, quat(r)] for r, t in poses], dtype=np.float32)


def cup(radius, height, thickness, origin, mass, mode, name):
    profile = np.array(
        [
            [0, -height / 2],
            [radius, -height / 2],
            [radius, height / 2],
            [radius - thickness, height / 2],
            [radius - thickness, -height / 2 + thickness],
            [0, -height / 2 + thickness],
        ]
    )
    mesh = trimesh.creation.revolve(profile, sections=32)
    assert mesh.is_watertight and mesh.volume > 0
    center = mesh.center_mass.copy()
    inertia = mesh.moment_inertia * (mass / mesh.volume)
    return BodyModel(
        mesh.vertices - center,
        mesh.faces,
        mass,
        inertia,
        mode=mode,
        translation=np.array(origin) + center,
        name=name,
    ), center


def smooth(a):
    a = np.clip(a, 0, 1)
    return a * a * (3 - 2 * a)


def plan(t):
    # Tilt around the cup centre; wrist position follows its fixed grasp offset.
    angle = np.deg2rad(125) * smooth((t - 0.6) / 1.5)
    if t > 3.1:
        angle *= 1 - smooth((t - 3.1) / 1.0)
    center = np.array([0.34, 0.30, 0.30]) + smooth((t - 0.2) / 0.6) * np.array(
        [0.035, 0, 0.025]
    )
    return center, Rotation.from_rotvec([0, angle, 0]).as_matrix()


def contained(q, pose, bodyid, com, r, h, th):
    local = (q - pose[bodyid, :3]) @ rotation(pose[bodyid, 3:]) + com
    return (
        (np.linalg.norm(local[:, :2], axis=1) < r - th + 0.001)
        & (local[:, 2] > -h / 2 + th - 0.001)
        & (local[:, 2] < h / 2 + 0.001)
    )


class PourMetadata(TypedDict):
    case: str
    motion: str
    friction: float
    particles: int
    particle_spacing: float
    receiver_neighbor_radius_m: float
    initial_liquid_ml: float
    inner: int
    steps_per_frame: int
    reference_input: str
    source_body: int
    receiver_body: int
    source_com: list[float]
    receiver_com: list[float]
    source_dimensions: list[float]
    receiver_dimensions: list[float]
    grasp: str
    rf: bool


def make_scene(
    frames: int = 260,
    steps_per_frame: int = 4,
    motion: str = "kinematic",
    *,
    refine: int = 1,
    inner: int = 5,
    friction: float | None = None,
) -> tuple[
    npt.NDArray[np.float32],
    list[JointModel],
    list[BodyModel],
    npt.NDArray[np.float64],
    PourMetadata,
]:
    # Friction now applies only to solid contacts, including dynamic grasp contacts.
    if friction is None:
        friction = 0.3 if motion == "dynamic" else 0.1
    # Load declared controls from the retained successful scene; never replay its state.
    path = ROOT / "examples/assets/panda/franka_pour_targets.npy"
    refs = np.load(path, allow_pickle=False)[: frames + 1].copy()
    if refs.shape != (frames + 1, 9) or not np.isfinite(refs).all():
        raise ValueError(
            "The stored pour reference does not cover the requested frames"
        )
    robot = SceneCfg(
        robot=URDFCfg(
            path=fixture.ASSET,
            position=(-0.08, 0.475, 0.04),
            joint_positions=dict(zip(fixture.JOINT_NAMES, refs[0])),
            stiffness=1e7,
        )
    ).to_model()
    for i, j in enumerate(robot.joints):
        j.target = refs[0][i]
        j.kp, j.kd = (1200.0, 50.0) if i < 7 else (1000.0, 18.8)
    source, source_com = cup(
        0.028, 0.10, 0.003, plan(0)[0], 0.08, "dynamic", "source_cup"
    )
    receiver, receiver_com = cup(
        0.065, 0.12, 0.004, [0.455, 0.30, 0.1055], 0.25, "static", "receiver_cup"
    )
    tablemesh = trimesh.creation.box(extents=[0.36, 0.32, 0.025])
    table = BodyModel(
        tablemesh.vertices,
        tablemesh.faces,
        10,
        np.eye(3),
        mode="static",
        translation=np.array([0.42, 0.30, 0.0325]),
        name="table",
    )
    bodies = [*robot.bodies, source, receiver, table]
    hand = robot.bodies[7]
    joint = JointModel(
        parent=7,
        child=10,
        kind="fixed",
        parent_position=rotation(hand.quaternion).T
        @ (source.translation - hand.translation),
        child_quaternion=hand.quaternion,
        stiffness=1e7,
        name="established_cup_grasp",
    )
    joints = [*robot.joints, joint]
    if motion == "kinematic":
        for b in bodies[1:11]:
            b.mode = "kinematic"
        for j in joints:
            j.kp = j.kd = j.effort = 0.0
    # Real fluid points; no cup-shaped liquid collision skin.
    dp = 0.006
    x, y, z = np.meshgrid(
        np.arange(-0.021, 0.022, dp),
        np.arange(-0.021, 0.022, dp),
        np.arange(-0.040, 0.022, dp),
        indexing="ij",
    )
    p = np.c_[x.ravel(), y.ravel(), z.ravel()]
    p = p[np.linalg.norm(p[:, :2], axis=1) < 0.023]
    if refine > 1:
        # Stratified subdivision preserves the exact initial water mass.
        # Fit the outer children to the inscribed radius of the 32-gon.
        dp /= refine
        offsets = (np.indices((refine,) * 3).reshape(3, -1).T - (refine - 1) / 2) * dp
        p = (p[:, None, :] + offsets).reshape(-1, 3)
        r = np.linalg.norm(p[:, :2], axis=1, keepdims=True)
        limit = 0.025 * np.cos(np.pi / 32) - 0.00055 - 0.2 * dp
        p[:, :2] *= np.minimum(1.0, limit / np.maximum(r, 1e-12))
    p += plan(0)[0]
    meta = {
        "case": "franka_liquid_pour",
        "motion": motion,
        "friction": friction,
        "particles": len(p),
        "particle_spacing": dp,
        "receiver_neighbor_radius_m": 1.65 * dp,
        "initial_liquid_ml": len(p) * dp**3 * 1e6,
        "inner": inner,
        "steps_per_frame": steps_per_frame,
        "reference_input": str(path),
        "source_body": 10,
        "receiver_body": 11,
        "source_com": source_com.tolist(),
        "receiver_com": receiver_com.tolist(),
        "source_dimensions": [0.028, 0.10, 0.003],
        "receiver_dimensions": [0.065, 0.12, 0.004],
        "grasp": "Initially established fixed hand/cup constraint; no pickup/frictional grasp acquisition",
        "rf": False,
    }
    return p.astype(np.float32), joints, bodies, refs, meta
