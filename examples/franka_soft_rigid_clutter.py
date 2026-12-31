"""Franka soft-rigid clutter bin picking: a dynamic 7-DOF arm reaches into a tray of mixed Neo-Hookean tetrahedral soft blocks and rigid cubes, pinches and lifts a squishy block, and drops it outside the tray.

Demonstrates coupled articulated-robot, multi-component volumetric tetrahedral
FEM, and multi-rigid-body clutter contact with zero penetration under Mesh
Hybrid DAT.
"""

# ruff: noqa: E402
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "examples")]

import numpy as np
import trimesh
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

import franka_cloth as fixture
from franka_pour import fk, smooth
from roller_wringer import make_tet_sponge
from dataclasses import replace
from enjade import (
    BodyModel,
    ContactSettings,
    MeshCfg,
    PlaneCfg,
    SceneCfg,
    Simulation,
    SimulationCfg,
    SolverSettings,
    URDFCfg,
)
from enjade.execution.trajectory import RecordedJointTrajectory


def make_dynamic_box(extent, center, mass: float, *, name: str, yaw: float = 0.0):
    mesh = trimesh.creation.box(extents=extent)
    size = np.asarray(extent, dtype=np.float64)
    inertia = np.diag((sum(size**2) - size**2) * mass / 12.0)
    q = Rotation.from_rotvec([0.0, 0.0, yaw]).as_quat()
    wxyz = np.array([q[3], q[0], q[1], q[2]], dtype=np.float64)
    return BodyModel(
        mesh.vertices.astype(np.float32),
        mesh.faces.astype(np.int32),
        mass,
        inertia,
        mode="dynamic",
        translation=np.asarray(center, dtype=np.float64),
        quaternion=wxyz,
        name=name,
    )


def make_static_box(extent, center, *, name: str):
    mesh = trimesh.creation.box(extents=extent)
    return BodyModel(
        mesh.vertices.astype(np.float32),
        mesh.faces.astype(np.int32),
        20.0,
        np.eye(3),
        mode="static",
        translation=np.asarray(center, dtype=np.float64),
        name=name,
    )


def build_soft_clutter():
    """Create 4 disjoint volumetric Neo-Hookean tetrahedral blocks inside the tray."""
    # 4 disjoint volumetric Neo-Hookean tetrahedral blocks with generous initial clearance.
    specs = [
        # (center_xy, size_xyz, z_bottom, dims, yaw)
        ((0.420, 0.000), (0.052, 0.050, 0.050), 0.003, (4, 4, 4), 0.0),    # Hero center cube
        ((0.345, -0.065), (0.048, 0.044, 0.042), 0.003, (4, 3, 3), 0.20),  # Neighbor soft block
        ((0.495, 0.062), (0.048, 0.048, 0.042), 0.003, (4, 4, 3), -0.25),  # Neighbor soft block
        ((0.350, 0.068), (0.046, 0.044, 0.040), 0.003, (3, 3, 3), 0.15),   # Neighbor soft block
    ]
    all_verts = []
    all_tets = []
    all_masses = []
    density = 850.0  # kg/m^3 silicone rubber
    hero_slice = None
    offset = 0
    for idx, ((cx, cy), (sx, sy, sz), zb, dims, yaw) in enumerate(specs):
        v, t, vol = make_tet_sponge(
            (-sx / 2, sx / 2), (-sy / 2, sy / 2), (0.0, sz), dims=dims
        )
        rot = Rotation.from_rotvec([0.0, 0.0, yaw]).as_matrix().astype(np.float32)
        v = v @ rot.T + np.array([cx, cy, zb], dtype=np.float32)
        if idx == 0:
            hero_slice = (offset, offset + len(v))
        all_verts.append(v)
        all_tets.append(t + offset)
        all_masses.append(np.full(len(v), density * vol / len(v), dtype=np.float64))
        offset += len(v)

    verts = np.vstack(all_verts).astype(np.float32)
    tets = np.vstack(all_tets).astype(np.int32)
    masses = np.concatenate(all_masses)
    return verts, tets, masses, hero_slice


def ee_target(t: float):
    """Top-down pick-and-drop trajectory into the soft-rigid clutter tray."""
    descend = smooth((t - 0.30) / 0.65)
    lift = smooth((t - 1.45) / 0.55)
    swing = smooth((t - 1.75) / 0.55)

    x = 0.420
    y = 0.0 + 0.23 * swing
    z = 0.220 - 0.180 * descend + 0.190 * lift - 0.050 * swing
    return np.array([x, y, z], dtype=np.float64)


def plan_arm(steps: int, hz: int):
    seed = np.r_[fixture.GRASP, 0.04, 0.04]
    robot = SceneCfg(
        robot=URDFCfg(
            path=fixture.ASSET,
            joint_positions=dict(zip(fixture.JOINT_NAMES, seed)),
            stiffness=1e6,
            self_collision=False,
        )
    ).to_model()
    # Tool pointing straight down (-Z), fingers opening along Y.
    orient = np.diag([1.0, -1.0, -1.0])
    tip_offset = orient @ np.array([0.0, 0.0, 0.103], dtype=np.float64)

    angles = np.array([0.0, -0.30, 0.0, -2.15, 0.0, 1.85, 0.785], dtype=np.float64)
    path = []
    max_err = 0.0
    for k in range(steps + 1):
        t = k / hz
        target = ee_target(t) - tip_offset

        def residual(a):
            r, p = fk(robot, a)
            return np.r_[
                p - target,
                0.15 * Rotation.from_matrix(orient.T @ r).as_rotvec(),
            ]

        bounds = (
            (
                [-2.8, -1.7, -2.8, -3.05, -2.8, 0.2, -2.8],
                [2.8, 1.7, 2.8, -0.07, 2.8, 3.4, 2.8],
            )
            if k == 0
            else (-np.inf, np.inf)
        )
        fit = least_squares(
            residual,
            angles,
            bounds=bounds,
            max_nfev=150,
            gtol=1e-9,
            xtol=1e-9,
            ftol=1e-9,
        )
        angles = fit.x
        if k == 0:
            angles = (angles + np.pi) % (2 * np.pi) - np.pi
        max_err = max(max_err, float(np.linalg.norm(residual(angles))))

        close = smooth((t - 1.00) / 0.40)
        release = smooth((t - 2.35) / 0.25)
        opening = 0.039 - 0.025 * close + 0.025 * release
        path.append(np.r_[angles, opening, opening])

    if max_err > 1e-3:
        raise RuntimeError(f"Franka clutter IK max residual too high: {max_err}")

    robot = SceneCfg(
        robot=URDFCfg(
            path=fixture.ASSET,
            joint_positions=dict(zip(fixture.JOINT_NAMES, path[0])),
            stiffness=1e6,
            self_collision=False,
        )
    ).to_model()
    for i, j in enumerate(robot.joints):
        j.target = float(path[0][i])
        j.kp, j.kd = (1400.0, 55.0) if i < 7 else (1000.0, 20.0)
    return robot, np.asarray(path, dtype=np.float64), max_err


def build_scene(steps: int, hz: int):
    robot, refs, ik_err = plan_arm(steps, hz)
    verts, tets, masses, hero_slice = build_soft_clutter()

    contact = ContactSettings(friction=1.2)
    soft_model = SceneCfg(
        fem=MeshCfg(positions=verts, tets=tets, mass=masses, solid=(30000.0, 0.35, 0.004)),
        name="franka_soft_rigid_clutter",
        contact=contact,
        planes={"floor": PlaneCfg()},
    )

    bodies = list(robot.bodies)
    joints = list(robot.joints)

    # 6 dynamic rigid blocks mixed into the tray alongside the 4 soft tet blocks.
    rigid_specs = [
        ([0.042, 0.040, 0.038], [0.495, -0.062, 0.022], 0.070, 0.25),
        ([0.040, 0.042, 0.036], [0.420, -0.078, 0.021], 0.065, -0.15),
        ([0.042, 0.040, 0.038], [0.422, 0.078, 0.022], 0.070, 0.15),
        ([0.038, 0.038, 0.036], [0.345, 0.000, 0.021], 0.060, -0.25),
        ([0.038, 0.038, 0.036], [0.496, -0.002, 0.021], 0.060, 0.30),
        ([0.040, 0.040, 0.034], [0.348, -0.062, 0.068], 0.055, 0.10),  # Stacked above soft neighbor
    ]
    for idx, (ext, pos, mass, yaw) in enumerate(rigid_specs):
        bodies.append(make_dynamic_box(ext, pos, mass, name=f"rigid_{idx}", yaw=yaw))

    # Open-top static tray centered at (0.42, 0.0), with non-overlapping corner walls.
    tx, ty = 0.42, 0.0
    tw, td, th, wall = 0.29, 0.27, 0.062, 0.012
    inner_d = td - 2.0 * wall - 0.002
    bodies.extend(
        [
            make_static_box([tw, wall, th], [tx, ty - td / 2, th / 2], name="tray_front"),
            make_static_box([tw, wall, th], [tx, ty + td / 2, th / 2], name="tray_back"),
            make_static_box([wall, inner_d, th], [tx - tw / 2, ty, th / 2], name="tray_left"),
            make_static_box([wall, inner_d, th], [tx + tw / 2, ty, th / 2], name="tray_right"),
        ]
    )

    model = replace(soft_model, obstacles=bodies, joints=joints).to_model()
    model.validate()
    return model, refs, hero_slice, ik_err


def main():
    ap = argparse.ArgumentParser(__doc__)
    ap.add_argument("--hz", type=int, default=240)
    ap.add_argument("--duration", type=float, default=3.0)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)
    steps = int(round(args.duration * args.hz))
    model, refs, hero_slice, ik_err = build_scene(steps, args.hz)

    solver = SolverSettings.mesh_hybrid()
    cfg = SimulationCfg(dt=1.0 / args.hz, solver=solver)
    sim = Simulation(model, cfg=cfg)

    commands = refs.astype(np.float32)
    controller = RecordedJointTrajectory(
        commands, gravity_compensation=True, update_velocity=True
    )
    run = sim.capture_run(controller=controller, record=steps)

    t0 = time.monotonic()
    status = run.launch(steps).result()
    elapsed = time.monotonic() - t0
    if status["error"] or status["completed"] != steps:
        raise RuntimeError(f"Franka soft-rigid clutter failed: {status}")

    fps = steps / max(elapsed, 1e-9)
    all_pos = run.records[0].positions.numpy()
    stride = max(1, args.hz // 60)
    positions = all_pos[::stride]
    hero_z_max = float(all_pos[:, hero_slice[0] : hero_slice[1], 2].mean(axis=1).max())
    hero_end = all_pos[-1, hero_slice[0] : hero_slice[1]]

    model.save(args.output / "model.npz")
    np.savez_compressed(args.output / "trajectory.npz", q=positions, dt=stride * cfg.dt)
    meta = dict(
        case="franka_soft_rigid_clutter",
        hz=args.hz,
        dt=stride * cfg.dt,
        steps=steps,
        outer=cfg.sweeps,
        inner=solver.inner,
        rf=True,
        hero_slice=list(hero_slice),
        ik_max_error=ik_err,
        wall_s=elapsed,
        fps=fps,
    )
    report = dict(
        passed=bool(np.isfinite(positions).all() and hero_z_max > 0.12),
        hero_max_mean_z_m=hero_z_max,
        hero_end_mean_xyz_m=hero_end.mean(0).tolist(),
        fps=fps,
        status=status,
    )
    (args.output / "run.json").write_text(json.dumps(meta, indent=2))
    (args.output / "report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
