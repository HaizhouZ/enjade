"""Kinematically controlled Franka pours MPM liquid between hollow rigid cups (SI)."""

# ruff: noqa: E402
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "examples")]
import numpy as np
import torch
import trimesh
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
import franka_cloth as fixture
from vertex_lab.model.body_model import BodyModel, rotation
from vertex_lab.model.joint_model import JointModel
from vertex_lab.model.robot import load_urdf
from vertex_lab.model.model import ContactSettings
from vertex_lab.model.mpm_lite import MPMLite, MPMLiquid, MPMSettings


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


def make_scene(frames=260, steps_per_frame=4, motion="kinematic"):
    initial = np.r_[fixture.GRASP, 0.029, 0.029]
    robot = load_urdf(
        fixture.ASSET,
        position=(-0.08, 0.475, 0.04),
        joint_positions=dict(zip(fixture.JOINT_NAMES, initial)),
        stiffness=1e7,
    )
    r0, _ = fk(robot, initial[:7])
    r0 = Rotation.from_rotvec([0, -np.pi / 2, 0]).as_matrix() @ r0
    offset = np.array([0.11, 0.002224, -0.00026])
    refs, errors = [], []
    angles = np.array([-0.5, -0.4, 0, -2, 0, 1.6, 0.7])
    # Planning bounds choose an unfolded IK branch; the dynamics still has no joint limits.
    bounds = (
        [-2.8, -1.7, -2.8, -3.05, -2.8, 0.3, -2.8],
        [2.8, 1.7, 2.8, -0.07, 2.8, 3.1, 2.8],
    )
    for frame in range(frames + 1):
        center, tilt = plan(frame / 60)
        target = center - tilt @ offset
        orientation = tilt @ r0

        def residual(q):
            r, p = fk(robot, q)
            return np.r_[
                p - target, 0.15 * Rotation.from_matrix(orientation.T @ r).as_rotvec()
            ]

        fit = least_squares(
            residual,
            angles,
            bounds=bounds if frame == 0 else (-np.inf, np.inf),
            max_nfev=100,
            gtol=1e-10,
            ftol=1e-10,
            xtol=1e-10,
        )
        angles = fit.x
        if frame == 0:
            # Native initial revolute coordinates are principal angles; later
            # targets remain continuous relative to this same initial branch.
            angles = (angles + np.pi) % (2 * np.pi) - np.pi
        errors.append(float(np.linalg.norm(residual(angles))))
        refs.append(np.r_[angles, 0.029, 0.029])
    if max(errors) > 2e-5:
        raise RuntimeError(f"Unreachable pour path: {max(errors)}")
    robot = load_urdf(
        fixture.ASSET,
        position=(-0.08, 0.475, 0.04),
        joint_positions=dict(zip(fixture.JOINT_NAMES, refs[0])),
        stiffness=1e7,
    )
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
    p = p[np.linalg.norm(p[:, :2], axis=1) < 0.023] + plan(0)[0]
    sim = MPMLite(
        p,
        dp**3,
        material=MPMLiquid(bulk_modulus=5e4, density=1000),
        settings=MPMSettings(
            nodes=25,
            spacing=0.025,
            dt=1 / (60 * steps_per_frame),
            sweeps=20,
            boundary=1,
        ),
    )
    bridge = sim.attach_fem_contact(
        bodies=bodies,
        joints=joints,
        inner=5,
        contact=ContactSettings(
            radius=0.0005,
            margin=0.003,
            stiffness=1e4,
            beta=1e5,
            friction=0.3,
            damping=0,
            capacity=32768,
        ),
    )
    meta = dict(
        case="franka_liquid_pour",
        motion=motion,
        settings=asdict(sim.settings),
        material=asdict(sim.material),
        particles=len(p),
        initial_liquid_ml=len(p) * dp**3 * 1e6,
        inner=5,
        steps_per_frame=steps_per_frame,
        ik_max_error=max(errors),
        source_body=10,
        receiver_body=11,
        source_com=source_com.tolist(),
        receiver_com=receiver_com.tolist(),
        source_dimensions=[0.028, 0.10, 0.003],
        receiver_dimensions=[0.065, 0.12, 0.004],
        grasp="Initially established fixed hand/cup constraint; no pickup/frictional grasp acquisition",
        rf=False,
    )
    return sim, bridge, bodies, np.array(refs), meta


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--frames", type=int, default=260)
    parser.add_argument("--steps-per-frame", type=int, default=4)
    parser.add_argument(
        "--motion", choices=["kinematic", "dynamic"], default="kinematic"
    )
    args = parser.parse_args()
    if args.steps_per_frame < 1:
        parser.error("steps-per-frame must be positive")
    args.output.mkdir(parents=True, exist_ok=False)
    sim, bridge, bodies, refs, meta = make_scene(
        args.frames, args.steps_per_frame, args.motion
    )
    (args.output / "run.json").write_text(json.dumps(meta, indent=2))
    np.savez_compressed(
        args.output / "geometry.npz",
        **{f"vertices_{i}": b.points for i, b in enumerate(bodies)},
        **{f"faces_{i}": b.triangles for i, b in enumerate(bodies)},
    )
    print("Built", meta, flush=True)
    before = bridge.world.body_pose.cpu().numpy().copy()
    sim.enable_graph()
    after = bridge.world.body_pose.cpu().numpy()
    assert np.max(abs(before - after)) < 1e-7, "Graph capture changed body state"
    print("Graph captured", flush=True)
    rows, positions, poses = [], [], []
    error = None
    start = time.monotonic()
    for frame in range(args.frames + 1):
        try:
            if frame:
                pose = bridge.world.body_pose.cpu().numpy()
                efforts = (
                    fixture.gravity_efforts(bridge.world.model, pose)
                    if args.motion == "dynamic"
                    else np.zeros(9)
                )
                for sub in range(args.steps_per_frame):
                    ref = refs[frame - 1] + (sub + 1) / args.steps_per_frame * (
                        refs[frame] - refs[frame - 1]
                    )
                    for j in range(9):
                        bridge.world.set_joint_control(
                            j,
                            target=float(ref[j]),
                            velocity=float((refs[frame, j] - refs[frame - 1, j]) * 60),
                            effort=float(efforts[j]),
                        )
                    if args.motion == "kinematic":
                        target = body_targets(bodies, bridge.world.model.joints, ref)
                        bridge.world.body_target.copy_(
                            torch.as_tensor(
                                target, device=bridge.world.body_target.device
                            )
                        )
                    sim.step()
            state = sim.snapshot()
            pose = bridge.world.body_pose.cpu().numpy().copy()
            snap = bridge.world.joint_snapshot()
            q = state["x"]

            def contained(bodyid, com, r, h, th):
                local = (q - pose[bodyid, :3]) @ rotation(pose[bodyid, 3:]) + com
                return (
                    (np.linalg.norm(local[:, :2], axis=1) < r - th + 0.001)
                    & (local[:, 2] > -h / 2 + th - 0.001)
                    & (local[:, 2] < h / 2 + 0.001)
                )

            source = contained(
                10, np.array(meta["source_com"]), *meta["source_dimensions"]
            )
            received = contained(
                11, np.array(meta["receiver_com"]), *meta["receiver_dimensions"]
            )
            J = np.linalg.det(state["F"])
            row = dict(
                frame=frame,
                time_s=state["time"],
                source_particles=int(source.sum()),
                received_particles=int(received.sum()),
                outside_cups=int((~(source | received)).sum()),
                volume_ratio=float(J.mean()),
                min_J=float(J.min()),
                max_J=float(J.max()),
                min_z=float(q[:, 2].min()),
                joint_anchor_error=float(np.max(abs(snap["anchor_residual"]))),
            )
            rows.append(row)
            positions.append(q)
            poses.append(pose)
            if frame % 10 == 0:
                print(row, flush=True)
        except (RuntimeError, ValueError) as exc:
            error = str(exc)
            dat = bridge.batch.nonlocal_step.retained_dat
            np.savez_compressed(
                args.output / "failure-dat.npz",
                I=dat.dat_i.cpu().numpy(),
                F=bridge.world.args[1].cpu().numpy(),
                geometry=dat.geometry.cpu().numpy(),
                header=bridge.world.header,
            )
            print(
                "Native count",
                bridge.batch.storage["count"].cpu().tolist(),
                "PCG diagnostic",
                bridge.pcg.diagnostic.cpu().tolist(),
                flush=True,
            )
            print("Failure", error, flush=True)
            break
    np.savez_compressed(
        args.output / "trajectory.npz",
        q=np.array(positions),
        body_pose=np.array(poses),
        dt=1 / 60,
        references=refs,
    )
    report = dict(
        error=error,
        completed_frames=len(rows) - 1,
        wall_seconds=time.monotonic() - start,
        rows=rows,
    )
    (args.output / "report.json").write_text(json.dumps(report, indent=2))
    print({k: v for k, v in report.items() if k != "rows"}, flush=True)
    if error:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
