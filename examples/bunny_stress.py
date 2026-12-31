"""Stanford Bunny tetrahedral FEM stability and performance stress test.

Uses ``examples/assets/bunny/bunny_tet.msh`` (1,869 vertices, 7,356 tetrahedra)
with default EnJade Mesh Hybrid DAT settings. Supports two modes:
  - ``press``: heavy dynamic rigid plate crushes a soft bunny >50% then releases it.
  - ``stack``: two soft bunnies (3,738 vertices, 14,712 tets) drop and collide.
"""

# ruff: noqa: E402
import argparse
import json
import sys
import time
from pathlib import Path

import meshio
import numpy as np
import trimesh

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dataclasses import replace
from enjade import (
    BodyModel,
    ContactSettings,
    JointModel,
    MeshCfg,
    PlaneCfg,
    SceneCfg,
    Simulation,
    SimulationCfg,
    SolverSettings,
)
from enjade.execution.trajectory import RecordedJointTrajectory

BUNNY_MSH = Path(__file__).with_name("assets") / "bunny" / "bunny_tet.msh"


def load_bunny_tet(scale: float = 0.09, z_bottom: float = 0.002):
    """Load the Stanford Bunny tetrahedral mesh, scaled to ~15 cm tall upright on +Z."""
    m = meshio.read(BUNNY_MSH)
    verts = m.points.astype(np.float64)
    tets = m.cells_dict["tetra"].astype(np.int32)
    # Orient upright (+Z up) and center XY at origin.
    # bunny0.msh has extents [0.93, 1.44, 1.97]; keep Z upright and scale to ~0.16 m tall.
    verts = verts * scale
    verts[:, 0] -= 0.5 * (verts[:, 0].min() + verts[:, 0].max())
    verts[:, 1] -= 0.5 * (verts[:, 1].min() + verts[:, 1].max())
    verts[:, 2] -= verts[:, 2].min() - z_bottom

    v0, v1, v2, v3 = verts[tets[:, 0]], verts[tets[:, 1]], verts[tets[:, 2]], verts[tets[:, 3]]
    vol6 = np.einsum("ij,ij->i", np.cross(v1 - v0, v2 - v0), v3 - v0)
    neg = vol6 < 0
    if np.any(neg):
        tets[neg, 1], tets[neg, 2] = tets[neg, 2].copy(), tets[neg, 1].copy()
        vol6 = np.abs(vol6)
    total_vol = float(vol6.sum() / 6.0)
    return verts.astype(np.float32), tets, total_vol


def signed_tet_volumes(verts: np.ndarray, tets: np.ndarray) -> np.ndarray:
    v0 = verts[tets[:, 0]]
    v1 = verts[tets[:, 1]]
    v2 = verts[tets[:, 2]]
    v3 = verts[tets[:, 3]]
    return np.einsum("ij,ij->i", np.cross(v1 - v0, v2 - v0), v3 - v0) / 6.0


def build_press_scene():
    verts, tets, total_vol = load_bunny_tet(scale=0.085, z_bottom=0.002)
    top_z = float(verts[:, 2].max())
    density = 500.0
    mass = density * total_vol / len(verts)

    soft = SceneCfg(
        fem=MeshCfg(positions=verts, tets=tets, mass=mass, solid=(40000.0, 0.3, 0.02)),
        name="bunny_press",
        contact=ContactSettings(rest_exclusion=0.002),
        planes={"floor": PlaneCfg()},
    )

    # Static guide frame above + dynamic heavy press plate driven by a prismatic Z joint.
    frame_mesh = trimesh.creation.box(extents=[0.06, 0.06, 0.04])
    frame_pos = np.array([0.0, 0.0, top_z + 0.16], dtype=np.float64)
    frame = BodyModel(
        frame_mesh.vertices.astype(np.float32),
        frame_mesh.faces.astype(np.int32),
        10.0,
        np.eye(3),
        mode="static",
        translation=frame_pos,
        name="press_frame",
    )

    plate_size = np.array([0.22, 0.22, 0.024], dtype=np.float64)
    plate_mesh = trimesh.creation.box(extents=plate_size)
    plate_mass = 2.0
    plate_inertia = np.diag((sum(plate_size**2) - plate_size**2) * plate_mass / 12.0)
    plate_pos = np.array([0.0, 0.0, top_z + 0.025], dtype=np.float64)
    plate = BodyModel(
        plate_mesh.vertices.astype(np.float32),
        plate_mesh.faces.astype(np.int32),
        plate_mass,
        plate_inertia,
        mode="dynamic",
        translation=plate_pos,
        name="press_plate",
    )
    joint = JointModel(
        0,
        1,
        "prismatic",
        parent_position=(plate_pos - frame_pos).tolist(),
        stiffness=1e6,
        kp=2500.0,
        kd=120.0,
        name="press_joint",
    )
    model = replace(soft, obstacles=[frame, plate], joints=[joint]).to_model()
    model.validate()
    return model, tets, top_z


def build_stack_scene():
    v1, t1, vol1 = load_bunny_tet(scale=0.080, z_bottom=0.005)
    top1 = float(v1[:, 2].max())
    v2 = v1.copy()
    # Slight XY offset + 90 deg yaw so the upper bunny tumbles naturally onto the lower one.
    c, s = np.cos(0.6), np.sin(0.6)
    rot = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=np.float32)
    v2 = v2 @ rot.T
    v2[:, 0] += 0.015
    v2[:, 2] += top1 + 0.025

    verts = np.vstack([v1, v2]).astype(np.float32)
    tets = np.vstack([t1, t1 + len(v1)]).astype(np.int32)
    density = 500.0
    mass = density * (2.0 * vol1) / len(verts)

    model = SceneCfg(
        fem=MeshCfg(positions=verts, tets=tets, mass=mass, solid=(45000.0, 0.3, 0.018)),
        name="bunny_stack",
        contact=ContactSettings(rest_exclusion=0.002),
        planes={"floor": PlaneCfg()},
    ).to_model()
    model.validate()
    return model, tets, float(verts[:, 2].max())


def main():
    ap = argparse.ArgumentParser(__doc__)
    ap.add_argument("--mode", choices=("press", "stack"), default="press")
    ap.add_argument("--hz", type=int, default=240)
    ap.add_argument("--duration", type=float, default=2.2)
    ap.add_argument("--worlds", type=int, default=1)
    ap.add_argument("--sweeps", type=int, default=10)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)
    steps = int(round(args.duration * args.hz))

    if args.mode == "press":
        model, tets, top_z = build_press_scene()
        t = np.arange(steps + 1, dtype=np.float64) / args.hz
        # Press down by 55% of bunny height during [0.2, 1.0]s, hold [1.0, 1.4]s, release [1.4, 2.0]s.
        down = np.clip((t - 0.20) / 0.80, 0.0, 1.0)
        down = down * down * (3.0 - 2.0 * down)
        up = np.clip((t - 1.40) / 0.60, 0.0, 1.0)
        up = up * up * (3.0 - 2.0 * up)
        stroke = 0.55 * top_z
        cmd = (-(stroke) * (down - up)).reshape(-1, 1).astype(np.float32)
        controller = RecordedJointTrajectory(cmd, update_velocity=True)
        solver = SolverSettings.mesh_hybrid()
    else:
        model, tets, top_z = build_stack_scene()
        controller = None
        solver = SolverSettings(
            inner=10,
            linesearch=True,
            point_dat=True,
            hybrid_dat_coordinates="unit",
        )

    cfg = SimulationCfg(dt=1.0 / args.hz, sweeps=args.sweeps, solver=solver)
    sim = Simulation(
        model,
        num_envs=args.worlds,
        cfg=cfg,
        cache_capacity=1048576,
        batch_execution="concurrent" if args.worlds > 1 else "serial",
    )
    run = sim.capture_run(controller=controller, record=steps if args.worlds == 1 else 0)

    t0 = time.monotonic()
    status = run.launch(steps).result()
    elapsed = time.monotonic() - t0
    if status["error"] or status["completed"] != steps:
        raise RuntimeError(f"Bunny stress ({args.mode}) failed: {status}")

    fps = steps * args.worlds / max(elapsed, 1e-9)
    report = dict(
        mode=args.mode,
        worlds=args.worlds,
        hz=args.hz,
        sweeps=args.sweeps,
        steps=steps,
        soft_vertices=model.soft_vertex_count,
        tets=len(tets),
        surface_triangles=len(model.surface_triangles),
        wall_s=elapsed,
        world_fps=fps,
        ms_per_batch_step=elapsed * 1000.0 / steps,
        status=status,
    )

    if args.worlds == 1:
        all_pos = run.records[0].positions.numpy()
        stride = max(1, args.hz // 60)
        positions = all_pos[::stride]
        soft_q = positions[:, : model.soft_vertex_count]

        # Stability audit across every recorded frame: inverted tets & ground penetration.
        min_vol_ratio = 1.0
        inverted_frames = 0
        rest_vols = signed_tet_volumes(soft_q[0], tets)
        for f in range(len(soft_q)):
            vols = signed_tet_volumes(soft_q[f], tets)
            if (vols <= 0).any():
                inverted_frames += 1
            min_vol_ratio = min(min_vol_ratio, float((vols / np.maximum(rest_vols, 1e-12)).min()))

        min_z = float(soft_q[:, :, 2].min())
        min_top_z = float(soft_q[:, :, 2].max(axis=1).min())
        end_top_z = float(soft_q[-1, :, 2].max())
        report.update(
            passed=bool(np.isfinite(positions).all() and inverted_frames == 0 and min_z > -1e-4),
            inverted_frames=inverted_frames,
            min_tet_vol_ratio=min_vol_ratio,
            min_z_m=min_z,
            start_top_z_m=top_z,
            min_compressed_top_z_m=min_top_z,
            end_top_z_m=end_top_z,
        )
        model.save(args.output / "model.npz")
        np.savez_compressed(args.output / "trajectory.npz", q=positions, dt=stride * cfg.dt)
        meta = dict(
            case=f"bunny_{args.mode}",
            hz=args.hz,
            dt=stride * cfg.dt,
            steps=steps,
            outer=cfg.sweeps,
            inner=solver.inner,
            rf=True,
        )
        (args.output / "run.json").write_text(json.dumps(meta, indent=2))

    (args.output / "report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
