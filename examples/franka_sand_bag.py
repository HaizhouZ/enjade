"""Dynamic Franka lifts a dynamic FEM bag of MPM sand onto a shelf (SI)."""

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
import trimesh
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from franka_pour import fk, smooth
import franka_cloth as fixture
from enjade import (
    BodyModel,
    ClothCfg,
    ContactSettings,
    MPMCfg,
    MPMSand,
    MPMSettings,
    SceneCfg,
    ShellMaterial,
    TriangleMeshCfg,
    URDFCfg,
)
from mpm_scene import fill_sack, make_mpm_scene, save_scene_inputs


def motion(t):
    lift = 0.31 * smooth((t - 0.5) / 1.4)
    slide = 0.20 * smooth((t - 1.9) / 1.3)
    lower = 0.11 * smooth((t - 3.2) / 1.1)
    return np.array([slide, 0, lift - lower])


def revolved_surface(profile, sectors=24, center=(0.3, 0.3)):
    """Outward wound connected surface of revolution, with optional pole ends."""
    points, rings, faces = [], [], []
    for radius, z in profile:
        ids = []
        for angle in [0.0] if radius == 0 else np.arange(sectors) * 2 * np.pi / sectors:
            ids.append(len(points))
            points.append(
                [
                    center[0] + radius * np.cos(angle),
                    center[1] + radius * np.sin(angle),
                    z,
                ]
            )
        rings.append(ids)
    for lower, upper in zip(rings[:-1], rings[1:]):
        for k in range(sectors):
            nxt = (k + 1) % sectors
            if len(lower) == 1:
                faces.append((lower[0], upper[nxt], upper[k]))
            elif len(upper) == 1:
                faces.append((lower[k], lower[nxt], upper[0]))
            else:
                faces.extend(
                    [
                        (lower[k], lower[nxt], upper[nxt]),
                        (lower[k], upper[nxt], upper[k]),
                    ]
                )
    return (
        np.asarray(points, np.float32),
        np.asarray(faces, np.int32),
        np.asarray(rings[-1], np.int32),
    )


def make_scene(frames):
    profile = [
        (0, 0.057),
        (0.025, 0.057),
        (0.044, 0.061),
        (0.0475, 0.075),
        (0.0475, 0.101),
        (0.0475, 0.126),
        (0.045, 0.143),
        (0.009, 0.158),
        (0.014, 0.230),
        (0.012, 0.247),
    ]
    bag, faces, rim = revolved_surface(profile, 24, center=(0.31, 0.30))
    cap = np.array([(rim[0], rim[k], rim[k + 1]) for k in range(1, len(rim) - 1)])
    mesh = trimesh.Trimesh(bag, np.concatenate([faces, cap]), process=False)
    contact = ContactSettings(
        radius=0.0005,
        margin=0.004,
        friction=1.0,
        capacity=32768,
        damping=0,
    )
    shell = ShellMaterial(young=5e7, poisson=0.35, thickness=0.0001, density=920)
    fem = ClothCfg(geometry=TriangleMeshCfg(vertices=bag, faces=faces), material=shell)
    initial = np.r_[fixture.GRASP, 0.020, 0.020]
    robot = SceneCfg(
        robot=URDFCfg(
            path=fixture.ASSET,
            position=(-0.08, 0.475, 0.04),
            joint_positions=dict(zip(fixture.JOINT_NAMES, initial)),
        )
    ).to_model()
    orientation = (
        Rotation.from_rotvec([0, -np.pi / 2, 0]).as_matrix() @ fk(robot, initial[:7])[0]
    )
    grip = np.array([0.31, 0.30, 0.236])
    offset = np.array([0.11, 0.002224, -0.00026])
    refs = []
    errors = []
    angles = np.array([-0.5, -0.4, 0, -2, 0, 1.6, 0.7])
    for frame in range(frames + 1):
        t = frame / 60
        shift = motion(min(t, 4.5))
        retreat = np.array([-0.07, 0, 0.12]) * smooth((t - 4.6) / 0.8)
        target = grip + shift + retreat - offset

        def residual(q):
            r, p = fk(robot, q)
            return np.r_[
                p - target, 0.15 * Rotation.from_matrix(orientation.T @ r).as_rotvec()
            ]

        fit = least_squares(
            residual,
            angles,
            max_nfev=100,
            gtol=1e-10,
            xtol=1e-10,
            ftol=1e-10,
            bounds=(
                [-2.8, -1.7, -2.8, -3.05, -2.8, 0.3, -2.8],
                [2.8, 1.7, 2.8, -0.07, 2.8, 3.1, 2.8],
            )
            if frame == 0
            else (-np.inf, np.inf),
        )
        angles = fit.x
        if frame == 0:
            angles = (angles + np.pi) % (2 * np.pi) - np.pi
        opening = 0.0155 - 0.0152 * smooth(t / 0.06) + 0.0407 * smooth((t - 4.5) / 0.2)
        refs.append(
            np.r_[
                angles,
                opening,
                opening,
            ]
        )
        errors.append(float(np.linalg.norm(residual(angles))))
    if max(errors) > 2e-5:
        raise RuntimeError(f"Unreachable motion: {max(errors)}")
    robot = SceneCfg(
        robot=URDFCfg(
            path=fixture.ASSET,
            position=(-0.08, 0.475, 0.04),
            joint_positions=dict(zip(fixture.JOINT_NAMES, refs[0])),
            stiffness=1e6,
        )
    ).to_model()
    for i, joint in enumerate(robot.joints):
        joint.target = float(refs[0][i])
        joint.kp, joint.kd = (800.0, 40.0) if i < 7 else (1000.0, 18.8)
    assert all(b.mode == "dynamic" for b in robot.bodies[1:])

    def box(name, extent, center):
        mesh = trimesh.creation.box(extents=extent)
        return BodyModel(
            mesh.vertices,
            mesh.faces,
            20,
            np.eye(3),
            mode="static",
            translation=np.array(center),
            name=name,
        )

    bodies = [
        *robot.bodies,
        box("floor", [1.2, 1.0, 0.04], [0.3, 0.35, 0.035]),
        box("shelf", [0.28, 0.30, 0.025], [0.54, 0.30, 0.2325]),
    ]
    dx = 0.0125
    q = np.stack(
        np.meshgrid(
            np.arange(-0.04375, 0.044, dx),
            np.arange(-0.04375, 0.044, dx),
            np.arange(0.076, 0.14, dx),
            indexing="ij",
        ),
        -1,
    ).reshape(-1, 3)
    q = q[np.linalg.norm(q[:, :2], axis=1) < 0.046]
    q[:, :2] += [0.31, 0.30]
    fill = len(q) * dx**3
    q, volumes = fill_sack(mesh, q, fill, shell, contact)
    sim = MPMCfg(
        positions=q,
        rest_volumes=volumes,
        material=MPMSand(),
        settings=MPMSettings(nodes=19, spacing=0.05, dt=1 / 240, sweeps=20, boundary=1),
    )
    bridge = make_mpm_scene(sim,
        fem=fem, bodies=bodies, joints=robot.joints, contact=contact, inner=5
    )
    sim = bridge.simulation.mpm
    meta = dict(
        case="franka_sand_bag",
        motion="dynamic joint PD + gravity feedforward; contact/friction grasp; no bag pins or attachment",
        settings=asdict(sim.settings),
        material=asdict(sim.material),
        shell=asdict(shell),
        particles=len(q),
        particle_spacing=dx,
        initial_volume_ml=fill * 1e6,
        sand_mass_kg=float(sim.mass.numpy().sum()),
        fem_vertices=len(bag),
        inner=5,
        ik_max_error=max(errors),
        shelf_top=0.245,
        release_s=4.5,
        finger_closing_effort_N=12.0,
        rest_cavity_ml=float(mesh.volume * 1e6),
        initial_fill_fraction=float(fill / mesh.volume),
    )
    return sim, bridge, bodies, fem, rim, np.array(refs), meta


def main():
    ap = argparse.ArgumentParser(__doc__)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--frames", type=int, default=360)
    a = ap.parse_args()
    a.output.mkdir(parents=True, exist_ok=False)
    sim, bridge, bodies, fem, rim, refs, meta = make_scene(a.frames)
    save_scene_inputs(a.output, meta, bodies)
    print("Built", meta, flush=True)
    bridge.simulation.enable_graph()
    print("Graph captured", flush=True)
    cap = np.array([(rim[0], rim[k], rim[k + 1]) for k in range(1, len(rim) - 1)])
    closed = np.concatenate([np.asarray(fem.geometry.faces), cap])
    rows = []
    qs = []
    bags = []
    poses = []
    error = None
    start = time.monotonic()
    try:
        for frame in range(a.frames + 1):
            if frame:
                efforts = fixture.gravity_efforts(
                    bridge.world.model, bridge.world.body_pose.numpy()
                )
                for sub in range(4):
                    t = (frame - 1 + (sub + 1) / 4) / 60
                    ref = refs[frame - 1] + (sub + 1) / 4 * (
                        refs[frame] - refs[frame - 1]
                    )
                    for j in range(9):
                        bridge.world.set_joint_control(
                            j,
                            target=float(ref[j]),
                            velocity=float((refs[frame, j] - refs[frame - 1, j]) * 60),
                            effort=float(
                                efforts[j]
                                - (
                                    12.0
                                    * smooth(t / 0.04)
                                    * (1 - smooth((t - meta["release_s"]) / 0.1))
                                    if j >= 7
                                    else 0.0
                                )
                            ),
                        )
                    bridge.simulation.step()
            s = sim.snapshot()
            bag = bridge.fem_positions.numpy()
            contains = trimesh.Trimesh(bag, closed, process=False).contains(s["x"])
            joint_error = float(
                np.abs(bridge.world.joint_snapshot()["anchor_residual"]).max()
            )
            row = dict(
                joint_anchor_error=joint_error,
                frame=frame,
                time_s=s["time"],
                sand_com=s["x"].mean(0).tolist(),
                bag_bottom=float(bag[:, 2].min()),
                outside_particles=int((~contains).sum()),
                volume_ratio=float(s["J"].mean()),
                max_speed=float(np.linalg.norm(s["v"], axis=1).max()),
                min_J=float(s["J"].min()),
                sand_xy_extent=np.ptp(s["x"][:, :2], axis=0).tolist(),
            )
            rows.append(row)
            qs.append(s["x"])
            bags.append(bag)
            poses.append(bridge.world.body_pose.numpy())
            if frame % 30 == 0:
                print(row, flush=True)
            if joint_error > 0.01:
                raise RuntimeError(f"Accepted joint error exceeds 10 mm: {joint_error}")
            if not np.isfinite(bag).all():
                raise RuntimeError("Nonfinite bag")
    except (RuntimeError, ValueError) as exc:
        error = str(exc)
        print("FAILED", error, flush=True)
    np.savez_compressed(
        a.output / "trajectory.npz",
        q=qs,
        bag=bags,
        bag_triangles=np.asarray(fem.geometry.faces),
        body_pose=poses,
        references=refs,
        rim=rim,
        bag_rest=np.asarray(fem.geometry.vertices),
        dt=1 / 60,
    )
    lifted = any(row["sand_com"][2] > 0.25 for row in rows)
    placed = bool(
        rows
        and 0.40 < rows[-1]["sand_com"][0] < 0.68
        and rows[-1]["sand_com"][2] > 0.245
        and abs(rows[-1]["bag_bottom"] - 0.245) < 0.002
    )
    report = dict(
        task_success=error is None
        and len(rows) == a.frames + 1
        and lifted
        and placed
        and all(row["outside_particles"] == 0 for row in rows),
        error=error,
        completed_frames=len(rows) - 1,
        wall_seconds=time.monotonic() - start,
        rows=rows,
    )
    (a.output / "report.json").write_text(json.dumps(report, indent=2))
    print({k: v for k, v in report.items() if k != "rows"}, flush=True)
    if error or (a.frames >= 360 and not report["task_success"]):
        raise SystemExit("Dynamic grasp/place acceptance failed")


if __name__ == "__main__":
    main()
