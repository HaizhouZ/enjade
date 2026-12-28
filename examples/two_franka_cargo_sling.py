"""Dual-Franka cargo sling: two dynamic 7-DOF arms catch falling rigid blocks in a cloth hammock and dump them into a bin.

Demonstrates coupled articulated-robot, thin-shell cloth, and multi-rigid-body
stacking with zero penetration under Mesh Hybrid DAT. All body poses and cloth
positions are pure solver outputs driven only by joint PD + gravity feedforward.
"""

# ruff: noqa: E402
import argparse
from dataclasses import replace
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
from franka_pour import fk, quat, smooth
from enjade import (
    ContactSettings,
    ShellMaterial,
    Simulation,
    SimulationCfg,
    SolverSettings,
)
from enjade.model.body_model import BodyModel
from enjade.model.robot import load_urdf
from enjade.model.trajectory import RecordedJointTrajectory


def sling_ee_target(t: float, side: int):
    """Target gripper-tip world position for left (side=0, -X) and right (side=1, +X) arm."""
    sign = -1.0 if side == 0 else 1.0
    # Phase 1 (0.0-1.15s): pinch cloth edges and form a deep U-pocket at z=0.28m to catch blocks.
    pocket = smooth((t - 0.12) / 0.25)
    # Phase 2 (1.15-2.00s): lift loaded hammock to z=0.39m and carry directly over the catch bin (+Y).
    lift = smooth((t - 1.15) / 0.85)
    # Phase 3 (2.00-2.80s): tilt hammock (raise right, lower left) over the bin.
    tilt = smooth((t - 2.00) / 0.80)
    # Phase 4 (2.05-2.60s): after left fingers open wide at 1.90s, drop left arm straight
    # DOWN (-Z) and slightly INWARD (+X) so the non-convex barbed finger pad clears cleanly
    # below the cloth edge without hooking it.
    retract = smooth((t - 2.05) / 0.50) if side == 0 else 0.0

    x_half = 0.156 - 0.016 * pocket - 0.010 * tilt - 0.04 * retract
    x_shift = -0.04 * lift
    x = x_shift + sign * x_half
    y = 0.0 + 0.20 * lift
    if side == 0:
        z = 0.28 + 0.10 * lift - 0.04 * tilt - 0.16 * retract
    else:
        z = 0.28 + 0.10 * lift + 0.14 * tilt
    return np.array([x, y, z], dtype=np.float64)


def plan_dual_arms(steps: int, hz: int):
    """Solve smooth IK trajectories for both opposing Franka arms."""
    robots = []
    refs = []
    max_err = 0.0
    for side in range(2):
        yaw_angle = 0.0 if side == 0 else np.pi
        yaw = Rotation.from_rotvec([0.0, 0.0, yaw_angle]).as_matrix()
        base = np.array([-0.56 if side == 0 else 0.56, 0.0, 0.0], dtype=np.float64)
        baseq = quat(yaw)
        seed = np.r_[fixture.GRASP, 0.025, 0.025]
        robot = load_urdf(
            fixture.ASSET,
            position=base,
            quaternion=baseq,
            joint_positions=dict(zip(fixture.JOINT_NAMES, seed)),
            stiffness=1e6,
            self_collision=False,
        )
        # Exact proven dual-Franka 45-deg vertical-pinch orientation from two_franka_sand_bag.py:
        # lower finger supports from below, upper finger clamps from above.
        rbase = yaw.T @ fk(robot, seed[:7])[0]
        pitch = (
            Rotation.from_rotvec([0.0, np.deg2rad(45.0), 0.0]).as_matrix()
            @ Rotation.from_rotvec([np.pi / 2.0, 0.0, 0.0]).as_matrix()
        )
        orient = (
            yaw
            @ pitch
            @ Rotation.from_rotvec([0.0, -np.pi / 2.0, 0.0]).as_matrix()
            @ rbase
        )
        tip_offset = yaw @ pitch @ np.array([0.11, 0.002224, -0.00026], dtype=np.float64)

        angles = np.array([-0.5, -0.4, 0.0, -2.0, 0.0, 1.6, 0.7], dtype=np.float64)
        path = []
        for k in range(steps + 1):
            t = k / hz
            target = sling_ee_target(t, side) - tip_offset

            def residual(a):
                r, p = fk(robot, a)
                return np.r_[
                    p - target,
                    0.12 * Rotation.from_matrix(orient.T @ r).as_rotvec(),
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
                max_nfev=200,
                gtol=1e-9,
                xtol=1e-9,
                ftol=1e-9,
            )
            angles = fit.x
            if k == 0:
                angles = (angles + np.pi) % (2 * np.pi) - np.pi
            max_err = max(max_err, float(np.linalg.norm(residual(angles))))
            # Start at 18 mm opening (clean vertical clearance above/below cloth),
            # then clamp rapidly within 0.05 s to -16 mm for strong continuous pinch force.
            # At t = 2.10 s (directly over the catch bin), the left arm opens fully to 40 mm
            # before retracting down & back so zero cloth vertices hook on the finger.
            close = smooth(t / 0.05)
            release = smooth((t - 1.90) / 0.15) if side == 0 else 0.0
            opening = 0.018 - 0.034 * close + 0.056 * release
            path.append(np.r_[angles, opening, opening])

        robot = load_urdf(
            fixture.ASSET,
            position=base,
            quaternion=baseq,
            joint_positions=dict(zip(fixture.JOINT_NAMES, path[0])),
            stiffness=1e6,
            self_collision=False,
        )
        for i, j in enumerate(robot.joints):
            j.target = float(path[0][i])
            j.kp, j.kd = (1600.0, 60.0) if i < 7 else (1200.0, 22.0)
        robots.append(robot)
        refs.append(np.asarray(path, dtype=np.float64))

    if max_err > 5e-3:
        raise RuntimeError(f"Dual-Franka IK max residual too high: {max_err}")
    return robots, np.stack(refs, axis=1), max_err


def make_dynamic_box(extent, center, mass: float, *, name: str, yaw: float = 0.0):
    mesh = trimesh.creation.box(extents=extent)
    size = np.asarray(extent, dtype=np.float64)
    inertia = np.diag((sum(size**2) - size**2) * mass / 12.0)
    q = Rotation.from_rotvec([0.0, 0.0, yaw]).as_quat()  # xyzw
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


def build_scene(steps: int, hz: int):
    robots, refs, ik_err = plan_dual_arms(steps, hz)

    # True tapered camping-hammock cloth sling:
    # - Gathers to 32 mm width at both ends (u = +-1) so the entire rim fits inside the Franka fingers.
    # - Widens to 250 mm at the center (u = 0) with high taut side rims (v = +-1 at z = 0.28 m)
    #   and a 55 mm deep center belly (z = 0.225 m) so cargo stays securely cradled in midair.
    # Cloth half-width 0.168 m keeps the cloth edge squarely on the flat finger pads
    # without reaching back into the non-convex L-notch behind panda_leftfinger's pad.
    nx, ny = 27, 17
    us = np.linspace(-1.0, 1.0, nx)
    vs = np.linspace(-1.0, 1.0, ny)
    gu, gv = np.meshgrid(us, vs, indexing="ij")
    gx = 0.168 * gu
    taper = 0.13 + 0.87 * np.power(np.clip(np.cos(0.5 * np.pi * gu), 0.0, 1.0), 0.65)
    gy = 0.125 * gv * taper
    # Keep both clamped ends flat at z = 0.280 m (via cos^3) so they clear the 45-deg lower
    # fingers cleanly at t=0, while curving into a deep 55 mm boat pocket in the middle.
    gz = 0.280 - 0.055 * np.power(np.clip(np.cos(0.5 * np.pi * gu), 0.0, 1.0), 3.0) * np.cos(0.5 * np.pi * gv)
    verts = np.column_stack([gx.ravel(), gy.ravel(), gz.ravel()]).astype(np.float32)
    rest_verts = verts.copy()
    a = np.arange(nx * ny).reshape(nx, ny)[:-1, :-1].ravel()
    tris = np.vstack(
        [np.stack([a, a + ny, a + 1], 1), np.stack([a + 1, a + ny, a + ny + 1], 1)]
    ).astype(np.int32)

    material = ShellMaterial(
        young=4.0e5,
        poisson=0.3,
        thickness=0.001,
        density=900.0,
        membrane_damping_time=0.003,
        bending_damping_time=0.01,
        bending_modulus=5.0e-6,
    )
    contact = ContactSettings(friction=1.2, rest_exclusion=0.001)
    cloth_model = material.create_model(
        rest_verts, tris, contact=contact, planes=[(0, 0, 1, 0)]
    )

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

    # 6 compact dynamic rigid cargo blocks centered above the hammock pocket.
    cargo_specs = [
        ([0.036, 0.036, 0.032], [-0.048, -0.022, 0.355], 0.024, 0.15),
        ([0.036, 0.036, 0.032], [0.000, -0.022, 0.360], 0.024, -0.15),
        ([0.036, 0.036, 0.032], [0.048, -0.022, 0.355], 0.024, 0.20),
        ([0.036, 0.036, 0.032], [-0.026, 0.024, 0.365], 0.024, -0.10),
        ([0.036, 0.036, 0.032], [0.026, 0.024, 0.368], 0.024, 0.18),
        ([0.040, 0.034, 0.032], [0.000, 0.000, 0.420], 0.026, 0.10),
    ]
    cargo_start = len(bodies)
    for idx, (ext, pos, mass, yaw) in enumerate(cargo_specs):
        bodies.append(make_dynamic_box(ext, pos, mass, name=f"cargo_{idx}", yaw=yaw))

    # Open-top static catch bin positioned directly beneath the dump zone (x=-0.04, y=+0.20)
    # with generous 0.30 x 0.28 m opening so all 6 cargo blocks pour cleanly inside.
    bx, by = -0.04, 0.20
    bw, bd, bh, wall = 0.30, 0.28, 0.085, 0.012
    inner_d = bd - 2.0 * wall - 0.002
    env_specs = [
        ([bw, wall, bh], [bx, by - bd / 2, bh / 2]),
        ([bw, wall, bh], [bx, by + bd / 2, bh / 2]),
        ([wall, inner_d, bh], [bx - bw / 2, by, bh / 2]),
        ([wall, inner_d, bh], [bx + bw / 2, by, bh / 2]),
    ]
    env_meshes = []
    for ext, off in env_specs:
        m = trimesh.creation.box(extents=ext)
        m.apply_translation(off)
        env_meshes.append(m)
    env_mesh = trimesh.util.concatenate(env_meshes)
    bodies.append(
        BodyModel(
            env_mesh.vertices.astype(np.float32),
            env_mesh.faces.astype(np.int32),
            20.0,
            np.eye(3),
            mode="static",
            translation=np.zeros(3, dtype=np.float64),
            name="catch_bin",
        )
    )

    model = cloth_model.with_bodies(bodies).with_joints(joints)
    model.validate()
    return model, verts, refs, cargo_start, len(cargo_specs), ik_err


def main():
    ap = argparse.ArgumentParser(__doc__)
    ap.add_argument("--hz", type=int, default=240)
    ap.add_argument("--duration", type=float, default=3.8)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)
    steps = int(round(args.duration * args.hz))
    model, cloth_q0, refs, cargo_start, n_cargo, ik_err = build_scene(steps, args.hz)

    solver = SolverSettings.mesh_hybrid()
    cfg = SimulationCfg(dt=1.0 / args.hz, solver=solver)
    sim = Simulation(model, cfg=cfg)

    q0 = sim.world.positions()
    q0[: len(cloth_q0)] = cloth_q0
    sim.world.set_kinematics(q0, np.zeros_like(q0))

    commands = refs.reshape(steps + 1, 18).astype(np.float32)
    controller = RecordedJointTrajectory(
        commands, gravity_compensation=True, update_velocity=True
    )
    run = sim.capture_run(controller=controller, record=steps)

    t0 = time.monotonic()
    status = run.launch(steps).result()
    elapsed = time.monotonic() - t0
    if status["error"] or status["completed"] != steps:
        raise RuntimeError(f"Dual-Franka cargo sling failed: {status}")

    fps = steps / max(elapsed, 1e-9)
    all_pos = run.records[0].positions.numpy()
    stride = max(1, args.hz // 60)
    positions = all_pos[::stride]
    # Compute cargo vertex Z summary from recorded positions.
    v_offset = model.soft_vertex_count + sum(
        len(b.points) for b in model.bodies[:cargo_start]
    )
    v_cargo = sum(len(b.points) for b in model.bodies[cargo_start : cargo_start + n_cargo])
    cargo_z = all_pos[:, v_offset : v_offset + v_cargo, 2].mean(axis=1)

    model.save(args.output / "model.npz")
    np.savez_compressed(args.output / "trajectory.npz", q=positions, dt=stride * cfg.dt)
    meta = dict(
        case="two_franka_cargo_sling",
        hz=args.hz,
        dt=stride * cfg.dt,
        steps=steps,
        outer=cfg.sweeps,
        inner=solver.inner,
        rf=True,
        cargo_count=n_cargo,
        ik_max_error=ik_err,
        wall_s=elapsed,
        fps=fps,
    )
    report = dict(
        passed=bool(np.isfinite(positions).all()),
        cargo_mean_z_start_m=float(cargo_z[0]),
        cargo_mean_z_mid_m=float(cargo_z[len(cargo_z) // 2]),
        cargo_mean_z_end_m=float(cargo_z[-1]),
        fps=fps,
        status=status,
    )
    (args.output / "run.json").write_text(json.dumps(meta, indent=2))
    (args.output / "report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
