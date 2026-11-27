"""Hanging FEM shell bag containing a shear-free, weakly compressible MPM liquid."""

# ruff: noqa: E402
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np
import trimesh
from vertex_lab.model.materials import ShellMaterial
from vertex_lab.model.scene import ContactSettings
from vertex_lab.model.particles import MPMAlgo, MPMLiquid, MPMSettings
from mpm_scene import make_mpm_scene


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


def make_scene(*, sweeps=20, inner=5):
    profile = [
        (0, 0.2),
        (0.025, 0.2),
        (0.05, 0.2),
        (0.075, 0.2),
        (0.1, 0.205),
        (0.115, 0.23),
        (0.12, 0.26),
        (0.12, 0.30),
        (0.12, 0.34),
        (0.115, 0.38),
        (0.11, 0.42),
        (0.105, 0.46),
    ]
    bag, faces, rim = revolved_surface(profile)
    contact = ContactSettings(
        radius=0.0005,
        margin=0.005,
        friction=0.0,
        stiffness=1e4,
        beta=1e5,
        capacity=16384,
    )
    shell = ShellMaterial(young=2e6, poisson=0.3, thickness=0.0005, density=1100)
    fem = shell.create_model(
        bag, faces, pinned_vertices=rim, contact=contact, name="hanging_bag"
    )
    dx = 0.0125
    q = np.stack(
        np.meshgrid(
            np.arange(-0.08125, 0.08126, dx),
            np.arange(-0.08125, 0.08126, dx),
            np.arange(0.22025, 0.314, dx),
            indexing="ij",
        ),
        axis=-1,
    ).reshape(-1, 3)
    q = q[np.linalg.norm(q[:, :2], axis=1) < 0.080]
    q[:, :2] += 0.3
    volume = np.full(len(q), dx**3)
    material = MPMLiquid(bulk_modulus=5e4, density=1000)
    settings = MPMSettings(
        nodes=13, spacing=0.05, dt=1 / 240, sweeps=sweeps, boundary=1
    )
    velocity = np.tile([0.12, 0, 0], (len(q), 1))
    sim = MPMAlgo(q, volume, velocity, material=material, settings=settings)
    bridge = make_mpm_scene(sim, fem=fem, contact=contact, inner=inner)
    return sim, bridge, fem, rim, shell


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--frames", type=int, default=120)
    parser.add_argument("--sweeps", type=int, default=20)
    parser.add_argument("--inner", type=int, default=5)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    sim, bridge, fem, rim, shell = make_scene(sweeps=args.sweeps, inner=args.inner)
    bag_rest = fem.rest.numpy()
    bag_faces = fem.surface_triangles.numpy()
    print(
        f"Built: {len(sim.x)} liquid particles, {bridge.surface} liquid surface vertices, {len(fem.rest)} FEM vertices",
        flush=True,
    )
    bridge.simulation.enable_graph()
    print("Captured coupled step", flush=True)
    rows, positions, bag_positions, surface_positions = [], [], [], []
    # Close only the diagnostic volume at the fixed open rim, never the physics mesh.
    cap = np.array(
        [(rim[0], rim[k], rim[k + 1]) for k in range(1, len(rim) - 1)], np.int32
    )
    closed = np.concatenate([bag_faces, cap])
    initial_volume = float(sim.volume.cpu().numpy().sum())
    start = time.monotonic()
    error = None
    try:
        for frame in range(args.frames + 1):
            if frame:
                for _ in range(4):
                    bridge.simulation.step()
            state = sim.snapshot()
            bag = bridge.fem_positions.cpu().numpy().copy()
            surface = bridge.surface_positions.cpu().numpy().copy()
            np.testing.assert_allclose(surface, state["x"], atol=2e-6, rtol=0)
            J = np.linalg.det(state["F"])
            container = trimesh.Trimesh(bag, closed, process=False)
            contained = container.contains(state["x"])
            pin_error = float(np.linalg.norm(bag[rim] - bag_rest[rim], axis=1).max())
            row = dict(
                frame=frame,
                time_s=state["time"],
                min_J=float(J.min()),
                max_J=float(J.max()),
                volume_ratio=float(
                    np.dot(J, sim.volume.cpu().numpy()) / initial_volume
                ),
                liquid_com=state["x"].mean(0).tolist(),
                max_speed_m_s=float(np.linalg.norm(state["v"], axis=1).max()),
                bag_bottom_m=float(bag[:, 2].min()),
                max_bag_displacement_m=float(
                    np.linalg.norm(bag - bag_rest, axis=1).max()
                ),
                outside_particles=int((~contained).sum()),
                pin_error_m=pin_error,
                contacts=int(bridge.world.contact_history.control[1].item()),
            )
            rows.append(row)
            positions.append(state["x"])
            bag_positions.append(bag)
            surface_positions.append(surface)
            if frame % 15 == 0:
                print(json.dumps(row), flush=True)
            if pin_error > 1e-7 or not np.isfinite(bag).all():
                raise RuntimeError("Invalid FEM/pin state")
            if not contained.all():
                raise RuntimeError(
                    f"{int((~contained).sum())} liquid particles outside bag"
                )
    except Exception as exc:
        error = str(exc)
        print(f"FAILED: {error}", flush=True)
    metadata = dict(
        settings=asdict(sim.settings),
        material=asdict(sim.material),
        shell=asdict(shell),
        inner=args.inner,
        liquid_particles=len(sim.x),
        fem_vertices=len(fem.rest),
        liquid_surface_vertices=bridge.surface,
        liquid_mass_kg=float(sim.mass.numpy().sum()),
        initial_liquid_volume_liters=initial_volume * 1000,
        bag_mass_kg=float(fem.data.particle_mass.numpy().sum()),
        frames_completed=len(rows) - 1,
        wall_s=time.monotonic() - start,
        error=error,
        limitations="Weakly compressible inviscid liquid, PIC numerical dissipation, particle-sampled contact, containment checked at rendered frames; no splash/remeshing or throughput claim",
    )
    (args.output / "run.json").write_text(json.dumps(metadata, indent=2))
    (args.output / "report.json").write_text(
        json.dumps(
            dict(rows=rows, passed=error is None and len(rows) == args.frames + 1),
            indent=2,
        )
    )
    if rows:
        np.savez_compressed(
            args.output / "trajectory.npz",
            q=positions,
            bag=bag_positions,
            bag_triangles=bag_faces,
            surface=surface_positions,
            triangles=bridge.surface_triangles,
            rim=rim,
            bag_rest=bag_rest,
        )
    if error:
        raise SystemExit(error)


if __name__ == "__main__":
    main()
