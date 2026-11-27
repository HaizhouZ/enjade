"""Two dynamic Frankas insert fingers under a sealed MPM/FEM sack and shelve it."""

# ruff: noqa: E402
import argparse
from dataclasses import asdict, replace
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "examples")]
import numpy as np
import trimesh
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
import franka_cloth as fixture
from franka_pour import fk, smooth, body_targets, quat
from sealed_sand_bag import make_contents
from vertex_lab.model.robot import load_urdf
from vertex_lab.model.body_model import BodyModel, rotation
from vertex_lab.model.particles import MPMAlgo, MPMSand, MPMSettings
from mpm_scene import make_mpm_scene


def trajectory(t, side):
    sign = 1 if side == 0 else -1
    insert = smooth((t - 0.25) / 0.85)
    withdraw = smooth((t - 5.8) / 1.0)
    x = 0.30 - sign * (0.235 - 0.105 * insert + 0.145 * withdraw)
    y = 0.30 + 0.28 * smooth((t - 2.8) / 1.4)
    z = 0.118 + 0.35 * smooth((t - 1.25) / 1.45) - 0.148 * smooth((t - 4.4) / 1.15)
    return np.array([x, y, z])


def plan(frames):
    if not isinstance(frames, int) or frames < 0:
        raise ValueError("frames must be a nonnegative integer")
    preflight_frames = (0, 60, 75)
    horizon = max(frames, max(preflight_frames))
    robots = []
    refs = []
    bases = []
    errors = []
    min_finger_z = []
    for side in range(2):
        yaw = Rotation.from_rotvec([0, 0, side * np.pi]).as_matrix()
        base = (
            np.array([-0.32, 0.48, 0.071])
            if side == 0
            else np.array([0.92, 0.12, 0.071])
        )
        baseq = quat(yaw)
        seed = np.r_[fixture.GRASP, 0.035, 0.035]
        robot = load_urdf(
            fixture.ASSET,
            position=base,
            quaternion=baseq,
            joint_positions=dict(zip(fixture.JOINT_NAMES, seed)),
            stiffness=1e6,
        )
        # Build common tool orientation in the left robot's frame.
        rbase = yaw.T @ fk(robot, seed[:7])[0]
        pitch = (
            Rotation.from_rotvec([0, np.deg2rad(45), 0]).as_matrix()
            @ Rotation.from_rotvec([np.pi / 2, 0, 0]).as_matrix()
        )
        orient = (
            yaw @ pitch @ Rotation.from_rotvec([0, -np.pi / 2, 0]).as_matrix() @ rbase
        )
        offset = yaw @ pitch @ np.array([0.11, 0.002224, -0.00026])
        angles = np.array([-0.5, -0.4, 0, -2, 0, 1.6, 0.7])
        path = []
        for frame in range(horizon + 1):
            target = trajectory(frame / 60, side) - offset

            def residual(a):
                r, p = fk(robot, a)
                return np.r_[
                    p - target, 0.15 * Rotation.from_matrix(orient.T @ r).as_rotvec()
                ]

            bounds = (
                (
                    [-2.8, -1.7, -2.8, -3.05, -2.8, 0.3, -2.8],
                    [2.8, 1.7, 2.8, -0.07, 2.8, 3.1, 2.8],
                )
                if frame == 0
                else (-np.inf, np.inf)
            )
            fit = least_squares(
                residual,
                angles,
                bounds=bounds,
                max_nfev=150,
                gtol=1e-10,
                xtol=1e-10,
                ftol=1e-10,
            )
            angles = fit.x
            if frame == 0:
                angles = (angles + np.pi) % (2 * np.pi) - np.pi
            errors.append(float(np.linalg.norm(residual(angles))))
            opening = (
                0.035
                - 0.035 * smooth((frame / 60 - 1.0) / 0.25)
                + 0.035 * smooth((frame / 60 - 5.65) / 0.15)
            )
            path.append(np.r_[angles, opening, opening])
        if max(errors) > 2e-5:
            raise RuntimeError(f"Unreachable two-arm trajectory {max(errors)}")
        robot = load_urdf(
            fixture.ASSET,
            position=base,
            quaternion=baseq,
            joint_positions=dict(zip(fixture.JOINT_NAMES, path[0])),
            stiffness=1e6,
        )
        for i, j in enumerate(robot.joints):
            j.target = float(path[0][i])
            j.kp, j.kd = (2000, 70) if i < 7 else (1000, 18.8)
        low = []
        for frame in preflight_frames:
            pose = body_targets(robot.bodies, robot.joints, path[frame])
            low.append(
                min(
                    float(
                        (b.points @ rotation(pose[k, 3:]).T + pose[k, :3])[:, 2].min()
                    )
                    for k, b in enumerate(robot.bodies)
                    if k >= 7
                )
            )
        min_finger_z.append(min(low))
        robots.append(robot)
        refs.append(path[: frames + 1])
        bases.append(dict(position=base.tolist(), quaternion=baseq.tolist()))
    info = dict(
        ik_max_error=max(errors),
        tool_min_z_m=min_finger_z,
        bases=bases,
        preflight_frames=list(preflight_frames),
    )
    if min(min_finger_z) < 0.0715:
        raise RuntimeError(f"Tool/floor clearance fails: {info}")
    return robots, np.stack(refs, axis=1), info


def main():
    ap = argparse.ArgumentParser(__doc__)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--frames", type=int, default=450)
    ap.add_argument("--plan-only", action="store_true")
    a = ap.parse_args()
    if a.frames < 0:
        ap.error("--frames must be nonnegative")
    a.output.mkdir(parents=True, exist_ok=False)
    robots, refs, info = plan(a.frames)
    (a.output / "plan.json").write_text(json.dumps(info, indent=2))
    print("Planned", info, flush=True)
    if a.plan_only:
        return
    bag, faces, seam, top, mesh, contact, shell, fem, q, volumes, dx = make_contents()
    bodies = []
    joints = []
    for robot in robots:
        offset = len(bodies)
        bodies.extend(robot.bodies)
        joints.extend(
            replace(
                j,
                parent=j.parent + offset if j.parent >= 0 else -1,
                child=j.child + offset,
            )
            for j in robot.joints
        )

    def box(name, extent, center):
        m = trimesh.creation.box(extents=extent)
        return BodyModel(
            m.vertices,
            m.faces,
            20,
            np.eye(3),
            mode="static",
            translation=np.array(center),
            name=name,
        )

    bodies.extend(
        [
            box("floor", [2.0, 1.6, 0.04], [0.3, 0.4, 0.051]),
            box("shelf", [0.48, 0.30, 0.025], [0.3, 0.58, 0.2575]),
        ]
    )
    sim = MPMAlgo(
        q,
        volumes,
        material=MPMSand(),
        settings=MPMSettings(nodes=25, spacing=0.04, dt=1 / 240, sweeps=20, boundary=1),
    )
    bridge = make_mpm_scene(sim,
        fem=fem, bodies=bodies, joints=joints, contact=contact, inner=5
    )
    meta = dict(
        case="two_franka_sealed_sack",
        settings=asdict(sim.settings),
        material=asdict(sim.material),
        shell=asdict(shell),
        particles=len(q),
        fem_vertices=len(bag),
        sand_mass_kg=float(sim.mass.numpy().sum()),
        initial_volume_ml=float(volumes.sum() * 1e6),
        inner=5,
        floor_top=0.071,
        shelf_top=0.27,
        robot_count=2,
        robot_bases=info["bases"],
        pinned_vertices=0,
        finger_closing_effort_N=35.0,
        tool_pitch_deg=45.0,
        finger_release_s=5.65,
        control="Dynamic joint PD plus gravity feedforward; lower fingers support the sealed sack; upper fingers clamp its edges; no attachments",
        plan=info,
    )
    (a.output / "run.json").write_text(json.dumps(meta, indent=2))
    np.savez_compressed(
        a.output / "geometry.npz",
        **{f"vertices_{i}": b.points for i, b in enumerate(bodies)},
        **{f"faces_{i}": b.triangles for i, b in enumerate(bodies)},
    )
    print("Built", meta, flush=True)
    bridge.simulation.enable_graph()
    print("Graph captured", flush=True)
    start = time.monotonic()
    qs = []
    bags = []
    poses = []
    rows = []
    error = None
    try:
        for frame in range(a.frames + 1):
            if frame:
                effort = fixture.gravity_efforts(
                    bridge.world.model, bridge.world.body_pose.cpu().numpy()
                )
                for sub in range(4):
                    ref = refs[frame - 1] + (sub + 1) / 4 * (
                        refs[frame] - refs[frame - 1]
                    )
                    speed = (refs[frame] - refs[frame - 1]) * 60
                    for j in range(18):
                        bridge.world.set_joint_control(
                            j,
                            target=float(ref.ravel()[j]),
                            velocity=float(speed.ravel()[j]),
                            effort=float(
                                effort[j]
                                - (
                                    35
                                    * smooth(
                                        ((frame - 1 + (sub + 1) / 4) / 60 - 1.0) / 0.20
                                    )
                                    * (
                                        1
                                        - smooth(
                                            ((frame - 1 + (sub + 1) / 4) / 60 - 5.65)
                                            / 0.15
                                        )
                                    )
                                    if j % 9 >= 7
                                    else 0
                                )
                            ),
                        )
                    bridge.simulation.step()
            s = sim.snapshot()
            x = bridge.fem_positions.cpu().numpy().copy()
            pose = bridge.world.body_pose.cpu().numpy().copy()
            m = trimesh.Trimesh(x, faces, process=False)
            outside = int((~m.contains(s["x"])).sum())
            joint = float(
                np.abs(bridge.world.joint_snapshot()["anchor_residual"]).max()
            )
            row = dict(
                frame=frame,
                time_s=s["time"],
                outside_particles=outside,
                bag_bottom_m=float(x[:, 2].min()),
                bag_com=x.mean(0).tolist(),
                sand_com=s["x"].mean(0).tolist(),
                bag_cavity_ml=float(m.volume * 1e6),
                material_volume_ml=float(np.dot(volumes, s["J"]) * 1e6),
                min_J=float(s["J"].min()),
                max_speed_m_s=float(np.linalg.norm(s["v"], axis=1).max()),
                joint_anchor_error_m=joint,
            )
            qs.append(s["x"])
            bags.append(x)
            poses.append(pose)
            rows.append(row)
            if frame % 30 == 0:
                print(row, flush=True)
            if outside or not np.isfinite(x).all() or joint > 0.01:
                raise RuntimeError(f"Invalid accepted state: {row}")
    except (RuntimeError, ValueError) as exc:
        error = str(exc)
    np.savez_compressed(
        a.output / "trajectory.npz",
        q=qs,
        bag=bags,
        bag_triangles=faces,
        bag_rest=bag,
        seam=seam,
        top=top,
        body_pose=poses,
        references=refs,
        dt=1 / 60,
    )
    lifted = any(r["bag_bottom_m"] > 0.22 for r in rows)
    placed = bool(
        rows
        and rows[-1]["sand_com"][1] > 0.45
        and abs(rows[-1]["bag_bottom_m"] - 0.27) < 0.003
    )
    report = dict(
        passed=error is None and len(rows) == a.frames + 1 and lifted and placed,
        error=error,
        lifted=lifted,
        placed=placed,
        wall_s=time.monotonic() - start,
        rows=rows,
    )
    (a.output / "report.json").write_text(json.dumps(report, indent=2))
    print({k: v for k, v in report.items() if k != "rows"}, flush=True)
    if error or not report["passed"]:
        raise SystemExit("Two-arm lift/place not accepted")


if __name__ == "__main__":
    main()
