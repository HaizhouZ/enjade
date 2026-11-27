"""Closed FEM construction sack filled with MPM sand, settling on a floor (SI)."""

# ruff: noqa: E402
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import numpy as np
import trimesh
from vertex_lab.model.body_model import BodyModel
from vertex_lab.model.materials import ShellMaterial
from vertex_lab.model.scene import ContactSettings
from vertex_lab.model.particles import MPMAlgo, MPMSand, MPMSettings
from mpm_scene import make_mpm_scene


def sack_mesh(nx=25, ny=17):
    """Two fabric panels sharing a sealed perimeter, with no open neck."""
    points, faces, maps, boundary = [], [], [], {}
    for side in (1, -1):
        ids = np.empty((nx, ny), np.int32)
        for i, u in enumerate(np.linspace(0, 1, nx)):
            for j, v in enumerate(np.linspace(0, 1, ny)):
                edge = i in (0, nx - 1) or j in (0, ny - 1)
                if side == -1 and edge:
                    ids[i, j] = boundary[i, j]
                    continue
                bulge = (max(0, np.sin(np.pi * u) * np.sin(np.pi * v))) ** 0.5
                z = 0.073 + 0.015 * (1 - bulge) + (0.083 * bulge if side == 1 else 0)
                ids[i, j] = len(points)
                # A shallow scalloped seam, not an inflated spherical pouch.
                points.append([0.30 + 0.36 * (u - 0.5), 0.30 + 0.22 * (v - 0.5), z])
                if edge:
                    boundary[i, j] = ids[i, j]
        for i in range(nx - 1):
            for j in range(ny - 1):
                a, b, c, d = ids[i, j], ids[i + 1, j], ids[i + 1, j + 1], ids[i, j + 1]
                pair = (
                    [(a, b, d), (b, c, d)]
                    if (i, j) in ((0, ny - 2), (nx - 2, 0))
                    else [(a, b, c), (a, c, d)]
                )
                faces.extend(pair if side == 1 else [t[::-1] for t in pair])
        maps.append(ids)
    perimeter = (
        [boundary[i, 0] for i in range(nx)]
        + [boundary[nx - 1, j] for j in range(1, ny)]
        + [boundary[i, ny - 1] for i in range(nx - 2, -1, -1)]
        + [boundary[0, j] for j in range(ny - 2, 0, -1)]
    )
    return (
        np.asarray(points, np.float32),
        np.asarray(faces, np.int32),
        np.asarray(perimeter, np.int32),
        maps[0],
    )


def make_contents():
    bag, faces, seam, top = sack_mesh()
    mesh = trimesh.Trimesh(bag, faces, process=False)
    assert mesh.is_watertight and mesh.is_winding_consistent and mesh.volume > 0
    contact = ContactSettings(
        radius=0.0005,
        margin=0.004,
        friction=0.65,
        stiffness=1e4,
        beta=1e5,
        capacity=32768,
        damping=0,
    )
    shell = ShellMaterial(young=5e7, poisson=0.35, thickness=0.0002, density=920)
    fem = shell.create_model(bag, faces, contact=contact, name="sealed_woven_sack")
    dx = 0.0125
    q = np.stack(
        np.meshgrid(
            np.arange(0.13, 0.471, dx),
            np.arange(0.20, 0.401, dx),
            np.arange(0.080, 0.159, dx),
            indexing="ij",
        ),
        -1,
    ).reshape(-1, 3)
    q = q[mesh.contains(q)]
    _, distance, _ = trimesh.proximity.closest_point(mesh, q)
    q = q[distance > 0.004]
    volumes = np.full(len(q), mesh.volume * 0.94 / len(q))
    return bag, faces, seam, top, mesh, contact, shell, fem, q, volumes, dx


def main():
    ap = argparse.ArgumentParser(__doc__)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--frames", type=int, default=120)
    args = ap.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    bag, faces, seam, top, mesh, contact, shell, fem, q, volumes, dx = make_contents()
    floor_mesh = trimesh.creation.box(extents=[0.9, 0.9, 0.04])
    floor = BodyModel(
        floor_mesh.vertices,
        floor_mesh.faces,
        20,
        np.eye(3),
        mode="static",
        translation=np.array([0.3, 0.3, 0.051]),
        name="floor",
    )
    sim = MPMAlgo(
        q,
        volumes,
        material=MPMSand(),
        settings=MPMSettings(
            nodes=25, spacing=0.025, dt=1 / 240, sweeps=20, boundary=1
        ),
    )
    bridge = make_mpm_scene(sim, fem=fem, bodies=[floor], contact=contact, inner=5)
    meta = dict(
        case="sealed_sand_bag",
        settings=asdict(sim.settings),
        material=asdict(sim.material),
        shell=asdict(shell),
        particles=len(q),
        fem_vertices=len(bag),
        inner=5,
        particle_spacing=dx,
        initial_volume_ml=float(volumes.sum() * 1e6),
        rest_cavity_ml=float(mesh.volume * 1e6),
        sand_mass_kg=float(sim.mass.numpy().sum()),
        floor_top=0.071,
        pinned_vertices=0,
        rendering="Opaque woven sealed exterior; no unconstrained sand isosurface. Interior MPM diagnostics remain separate.",
    )
    (args.output / "run.json").write_text(json.dumps(meta, indent=2))
    print(meta, flush=True)
    bridge.simulation.enable_graph()
    print("Graph captured", flush=True)
    start = time.monotonic()
    qs = []
    bags = []
    rows = []
    error = None
    try:
        for frame in range(args.frames + 1):
            if frame:
                for _ in range(4):
                    bridge.simulation.step()
            state = sim.snapshot()
            x = bridge.fem_positions.cpu().numpy().copy()
            m = trimesh.Trimesh(x, faces, process=False)
            outside = int((~m.contains(state["x"])).sum())
            row = dict(
                frame=frame,
                time_s=state["time"],
                outside_particles=outside,
                bag_bottom_m=float(x[:, 2].min()),
                bag_height_m=float(np.ptp(x[:, 2])),
                bag_cavity_ml=float(m.volume * 1e6),
                material_volume_ml=float(np.dot(volumes, state["J"]) * 1e6),
                min_J=float(state["J"].min()),
                max_speed_m_s=float(np.linalg.norm(state["v"], axis=1).max()),
            )
            qs.append(state["x"])
            bags.append(x)
            rows.append(row)
            if frame % 20 == 0:
                print(row, flush=True)
            if not np.isfinite(x).all() or outside or row["min_J"] <= 0:
                raise RuntimeError("Containment or finite-state check failed")
    except (RuntimeError, ValueError) as exc:
        error = str(exc)
    np.savez_compressed(
        args.output / "trajectory.npz",
        q=qs,
        bag=bags,
        bag_triangles=faces,
        bag_rest=bag,
        seam=seam,
        top=top,
        dt=1 / 60,
    )
    report = dict(
        passed=error is None and len(rows) == args.frames + 1,
        error=error,
        wall_s=time.monotonic() - start,
        rows=rows,
    )
    (args.output / "report.json").write_text(json.dumps(report, indent=2))
    print({k: v for k, v in report.items() if k != "rows"}, flush=True)
    if error:
        raise SystemExit(error)


if __name__ == "__main__":
    main()
