"""Counter-rotating rigid roller wringer compressing multi-layer cloth or a soft tet sponge.

Demonstrates zero-penetration high-compression rigid-deformable contact under
Hybrid DAT. Supports two modes:
  - ``cloth``: 4-layer folded thin shell fed through a narrow roller nip.
  - ``sponge``: volumetric Neo-Hookean tetrahedral block compressed >50% through the nip.
"""

# ruff: noqa: E402
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import trimesh

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from enjade import (
    ContactSettings,
    Model,
    ShellMaterial,
    Simulation,
    SimulationCfg,
    SolverSettings,
)
from enjade.model.body_model import BodyModel
from enjade.model.joints import JointModel
from enjade.model.trajectory import RecordedJointTrajectory


def make_roller(radius: float, length: float, center, *, name: str, mass: float = 2.0):
    """Build a Y-axis cylinder BodyModel with closed end caps."""
    cyl = trimesh.creation.cylinder(radius=radius, height=length, sections=36)
    # Rotate local Z-axis to world Y-axis.
    rot = trimesh.transformations.rotation_matrix(-np.pi / 2, [1, 0, 0])
    cyl.apply_transform(rot)
    ixz = mass * (3 * radius**2 + length**2) / 12.0
    iy = 0.5 * mass * radius**2
    inertia = np.diag([ixz, iy, ixz])
    return BodyModel(
        cyl.vertices.astype(np.float32),
        cyl.faces.astype(np.int32),
        mass,
        inertia,
        mode="dynamic",
        translation=np.asarray(center, dtype=np.float64),
        name=name,
    )


def make_static_box(extent, center, *, name: str):
    mesh = trimesh.creation.box(extents=extent)
    return BodyModel(
        mesh.vertices.astype(np.float32),
        mesh.faces.astype(np.int32),
        10.0,
        np.eye(3),
        mode="static",
        translation=np.asarray(center, dtype=np.float64),
        name=name,
    )


def make_folded_cloth(z_base: float):
    """Build a 4-layer folded cloth strip positioned to feed into the roller nip."""
    # Strip runs along X, folded back and forth into 4 stacked layers.
    # Start near x = -0.022 (inside the roller entry funnel) back to x = -0.112.
    nx = 13
    ny = 13
    layer_x = np.linspace(-0.112, -0.022, nx)
    x = np.r_[layer_x, layer_x[::-1], layer_x, layer_x[::-1]]
    z = z_base + 0.0014 * (np.arange(len(x)) // nx)
    y = np.linspace(-0.055, 0.055, ny)

    def strip(u, h):
        return np.column_stack((u.repeat(ny), np.tile(y, len(u)), h.repeat(ny))).astype(
            np.float32
        )

    folded = strip(x, z)
    arc = np.r_[0.0, np.hypot(np.diff(x), np.diff(z)).cumsum()]
    rest = strip(arc, np.full_like(z, 0.01))
    a = np.arange(len(folded)).reshape(-1, ny)[:-1, :-1].ravel()
    triangles = np.vstack(
        [np.stack([a, a + ny, a + 1], 1), np.stack([a + 1, a + ny, a + ny + 1], 1)]
    ).astype(np.int32)
    return rest, folded, triangles


def make_tet_sponge(x_range, y_range, z_range, dims=(12, 8, 4)):
    """Build a regular hexahedral grid subdivided into 5 tetrahedra per cell."""
    nx, ny, nz = dims
    xs = np.linspace(x_range[0], x_range[1], nx + 1)
    ys = np.linspace(y_range[0], y_range[1], ny + 1)
    zs = np.linspace(z_range[0], z_range[1], nz + 1)
    grid = np.stack(np.meshgrid(xs, ys, zs, indexing="ij"), axis=-1)
    verts = grid.reshape(-1, 3).astype(np.float32)

    def vid(i, j, k):
        return (i * (ny + 1) + j) * (nz + 1) + k

    tets = []
    for i in range(nx):
        for j in range(ny):
            for k in range(nz):
                v000 = vid(i, j, k)
                v100 = vid(i + 1, j, k)
                v010 = vid(i, j + 1, k)
                v110 = vid(i + 1, j + 1, k)
                v001 = vid(i, j, k + 1)
                v101 = vid(i + 1, j, k + 1)
                v011 = vid(i, j + 1, k + 1)
                v111 = vid(i + 1, j + 1, k + 1)
                if (i + j + k) % 2 == 0:
                    cell = [
                        (v000, v100, v110, v101),
                        (v000, v110, v010, v011),
                        (v000, v011, v001, v101),
                        (v111, v110, v101, v011),
                        (v000, v110, v101, v011),
                    ]
                else:
                    cell = [
                        (v100, v110, v010, v111),
                        (v000, v100, v010, v001),
                        (v100, v101, v001, v111),
                        (v010, v001, v011, v111),
                        (v100, v010, v001, v111),
                    ]
                tets.extend(cell)
    tets = np.asarray(tets, dtype=np.int32)

    # Fix orientation so every tet has positive signed volume.
    v0 = verts[tets[:, 0]]
    v1 = verts[tets[:, 1]]
    v2 = verts[tets[:, 2]]
    v3 = verts[tets[:, 3]]
    vol6 = np.einsum("ij,ij->i", np.cross(v1 - v0, v2 - v0), v3 - v0)
    flip = vol6 < 0
    if np.any(flip):
        tets[flip, 1], tets[flip, 2] = tets[flip, 2].copy(), tets[flip, 1].copy()
    total_vol = float(np.abs(vol6).sum() / 6.0)
    return verts, tets, total_vol


def tet_surface_triangles(verts: np.ndarray, tets: np.ndarray) -> np.ndarray:
    """Extract exact outward-oriented boundary triangles from a tetrahedral mesh."""
    face_map = {}
    for a, b, c, d in tets:
        for f, opp in (
            ((a, b, c), d),
            ((a, b, d), c),
            ((a, c, d), b),
            ((b, c, d), a),
        ):
            key = tuple(sorted(f))
            if key in face_map:
                face_map[key] = None
            else:
                face_map[key] = (f, opp)
    tris = []
    for entry in face_map.values():
        if entry is None:
            continue
        (i, j, k), opp = entry
        n = np.cross(verts[j] - verts[i], verts[k] - verts[i])
        if np.dot(n, verts[opp] - verts[i]) > 0:
            j, k = k, j
        tris.append((i, j, k))
    return np.asarray(tris, dtype=np.int32)


def build_scene(mode: str):
    radius = 0.036
    length = 0.16
    z_low = 0.068
    nip_bottom = z_low + radius  # 0.104 m (gives full clearance so sponge lands flat on floor)

    if mode == "cloth":
        gap = 0.0042  # 4.2 mm nip for 4-layer folded cloth (~5.5 mm tall)
        rest, initial_soft, triangles = make_folded_cloth(nip_bottom + 0.0012)
        material = ShellMaterial(
            young=1e5,
            poisson=0.3,
            thickness=0.0005,
            density=800.0,
            membrane_damping_time=0.002,
            bending_damping_time=0.01,
            bending_modulus=7.11e-7,
        )
        contact = ContactSettings(friction=1.2, rest_exclusion=0.001, capacity=32768)
        soft_model = material.create_model(
            rest, triangles, contact=contact, planes=[(0, 0, 1, 0)]
        )
    elif mode == "sponge":
        gap = 0.014  # 14 mm nip smoothly compresses 24 mm sponge by 42%
        verts, tets, total_vol = make_tet_sponge(
            x_range=(-0.125, -0.028),
            y_range=(-0.045, 0.045),
            z_range=(nip_bottom + 0.0008, nip_bottom + 0.0248),
            dims=(12, 8, 4),
        )
        initial_soft = verts.copy()
        density = 400.0  # kg/m^3 viscoelastic foam
        per_vertex_mass = density * total_vol / len(verts)
        contact = ContactSettings(friction=1.2)
        soft_model = Model.mesh(
            verts,
            tets=tets,
            mass=per_vertex_mass,
            solid=(6.0e4, 0.30, 0.030),
            planes=[(0, 0, 1, 0)],
            contact=contact,
            name="roller_wringer_sponge",
        )
    else:
        raise ValueError(f"Unsupported mode: {mode}")

    # Static feed table is body 0 (frame parent for all joints; Mesh Hybrid DAT
    # requires joints to attach to a static body rather than world parent -1).
    table_h = 0.012
    table_center = np.array([-0.095, 0.0, nip_bottom - table_h / 2.0 - 0.0005])
    feed_table = make_static_box(
        [0.14, 0.16, table_h],
        table_center,
        name="feed_table",
    )
    z_high = nip_bottom + gap + radius
    low_center = np.array([0.0, 0.0, z_low])
    high_center = np.array([0.0, 0.0, z_high])
    lower_roller = make_roller(radius, length, low_center, name="lower_roller")
    upper_roller = make_roller(radius, length, high_center, name="upper_roller")
    pusher_size = np.array([0.016, 0.13, 0.026])
    pusher_mesh = trimesh.creation.box(extents=pusher_size)
    pusher_mass = 0.4
    pusher_inertia = np.diag((sum(pusher_size**2) - pusher_size**2) * pusher_mass / 12)
    pusher_center = np.array([-0.140, 0.0, nip_bottom + 0.014])
    pusher = BodyModel(
        pusher_mesh.vertices.astype(np.float32),
        pusher_mesh.faces.astype(np.int32),
        pusher_mass,
        pusher_inertia,
        mode="dynamic",
        translation=pusher_center,
        name="pusher",
    )

    # Joint quaternion mapping local +Z to world +Y (rotation -90 deg about X).
    q_y = [2**-0.5, -(2**-0.5), 0.0, 0.0]
    # Joint quaternion mapping local +Z to world +X (rotation +90 deg about Y).
    q_x = [2**-0.5, 0.0, 2**-0.5, 0.0]

    j_low = JointModel(
        0,
        1,
        "revolute",
        parent_position=(low_center - table_center).tolist(),
        parent_quaternion=q_y,
        child_quaternion=q_y,
        stiffness=1e6,
        kp=600.0,
        kd=30.0,
        name="lower_roller_joint",
    )
    j_high = JointModel(
        0,
        2,
        "revolute",
        parent_position=(high_center - table_center).tolist(),
        parent_quaternion=q_y,
        child_quaternion=q_y,
        stiffness=1e6,
        kp=600.0,
        kd=30.0,
        name="upper_roller_joint",
    )
    j_push = JointModel(
        0,
        3,
        "prismatic",
        parent_position=(pusher_center - table_center).tolist(),
        parent_quaternion=q_x,
        child_quaternion=q_x,
        stiffness=1e6,
        kp=400.0,
        kd=25.0,
        name="pusher_joint",
    )

    model = soft_model.with_bodies([feed_table, lower_roller, upper_roller, pusher])
    model = model.with_joints([j_low, j_high, j_push])
    model.validate()
    return model, initial_soft, dict(radius=radius, gap=gap, z_low=z_low, z_high=z_high)


def main():
    ap = argparse.ArgumentParser(__doc__)
    ap.add_argument("--mode", choices=("cloth", "sponge"), default="cloth")
    ap.add_argument("--hz", type=int, default=240)
    ap.add_argument("--duration", type=float, default=2.6)
    ap.add_argument("--omega", type=float, default=5.0, help="Roller angular speed (rad/s)")
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)
    model, initial_soft, geom = build_scene(args.mode)
    solver = SolverSettings.mesh_hybrid()
    cfg = SimulationCfg(dt=1.0 / args.hz, solver=solver)
    sim = Simulation(model, cfg=cfg, cache_capacity=1048576)

    q0 = sim.world.positions()
    q0[: len(initial_soft)] = initial_soft
    sim.world.set_kinematics(q0, np.zeros_like(q0))

    steps = int(round(args.duration * args.hz))
    t = np.arange(steps + 1, dtype=np.float64) / args.hz
    # Smooth ramp-up then smooth stop once the sheet/sponge has exited the nip.
    ramp_up = np.clip(t / 0.25, 0.0, 1.0)
    ramp_down = 1.0 - np.clip((t - 1.90) / 0.30, 0.0, 1.0)
    angle = args.omega * np.cumsum(ramp_up * ramp_down) / args.hz
    # Pusher gently nudges the trailing edge into the nip during t in [0.1, 0.85] s, then stops.
    push_s = np.clip((t - 0.10) / 0.75, 0.0, 1.0)
    push_s = push_s * push_s * (3.0 - 2.0 * push_s)
    push_x = 0.078 * push_s

    commands = np.zeros((steps + 1, 3), dtype=np.float32)
    commands[:, 0] = angle.astype(np.float32)
    commands[:, 1] = (-angle).astype(np.float32)
    commands[:, 2] = push_x.astype(np.float32)

    controller = RecordedJointTrajectory(commands, update_velocity=True)
    run = sim.capture_run(controller=controller, record=steps)

    t0 = time.monotonic()
    status = run.launch(steps).result()
    elapsed = time.monotonic() - t0
    if status["error"] or status["completed"] != steps:
        raise RuntimeError(f"Roller wringer ({args.mode}) failed: {status}")

    positions = run.records[0].positions.numpy()
    soft_q = positions[:, : model.soft_vertex_count]
    min_x_end = float(soft_q[-1, :, 0].min())
    max_x_end = float(soft_q[-1, :, 0].max())
    mean_x_start = float(soft_q[0, :, 0].mean())
    mean_x_end = float(soft_q[-1, :, 0].mean())
    fps = steps / max(elapsed, 1e-9)

    model.save(args.output / "model.npz")
    np.savez_compressed(args.output / "trajectory.npz", q=positions, dt=cfg.dt)
    meta = dict(
        case=f"roller_wringer_{args.mode}",
        mode=args.mode,
        hz=args.hz,
        dt=cfg.dt,
        steps=steps,
        outer=cfg.sweeps,
        inner=solver.inner,
        rf=True,
        omega_rad_s=args.omega,
        geometry=geom,
        soft_vertices=model.soft_vertex_count,
        wall_s=elapsed,
        fps=fps,
    )
    report = dict(
        passed=bool(np.isfinite(positions).all() and mean_x_end > 0.0),
        mean_x_start_m=mean_x_start,
        mean_x_end_m=mean_x_end,
        min_x_end_m=min_x_end,
        max_x_end_m=max_x_end,
        fps=fps,
        status=status,
    )
    (args.output / "run.json").write_text(json.dumps(meta, indent=2))
    (args.output / "report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
