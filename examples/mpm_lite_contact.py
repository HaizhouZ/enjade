"""Elastic MPM cube contacting a rigid mesh through native FEM/LocalPCG/DAT."""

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
from vertex_lab.model.particles import MPMAlgo, MPMSettings
from vertex_lab.model.scene import Model
from vertex_lab.solver.runtime import Simulation, SolverSettings
from vertex_lab.model.body_model import BodyModel
from vertex_lab.model.scene import ContactSettings


def make_scene(*, dynamic=False, sweeps=20, inner=5, normal_form="fb"):
    h = 0.05
    x = (np.indices((4, 4, 4)).reshape(3, -1).T + 0.5) * 0.025 + [0.25, 0.25, 0.3]
    settings = MPMSettings(
        nodes=13,
        spacing=h,
        dt=1 / 240,
        sweeps=sweeps,
        boundary=1,
        gravity=(0, 0, 0) if dynamic else (0, 0, -9.81),
    )
    velocity = np.tile([0, 0, -0.1], (len(x), 1)) if dynamic else None
    mpm = MPMAlgo(x, 0.025**3, velocity, settings=settings)
    surface = trimesh.creation.box(extents=[0.1, 0.1, 0.1])
    surface.apply_translation([0.3, 0.3, 0.35])
    obstacle = trimesh.creation.box(extents=[0.5, 0.5, 0.05])
    mass = 1.0
    inertia = np.diag(
        [mass * (0.5**2 + 0.05**2) / 12] * 2 + [mass * (0.5**2 + 0.5**2) / 12]
    )
    body = BodyModel(
        obstacle.vertices,
        obstacle.faces,
        mass,
        inertia,
        mode="dynamic" if dynamic else "static",
        translation=np.array([0.3, 0.3, 0.2748 if dynamic else 0.15]),
        name="rigid_slab",
    )
    model = Model.mesh([], bodies=[body], contact=ContactSettings(normal_form=normal_form),
                       mpm=mpm, mpm_surface_vertices=surface.vertices,
                       mpm_surface_triangles=surface.faces)
    simulation = Simulation([model], dt=settings.dt, gravity=settings.gravity,
                            sweeps=sweeps, solver_options=SolverSettings(inner=inner))
    faces = model.surface_triangles.numpy()
    faces = faces[np.all((faces >= mpm.nodes) & (faces < mpm.nodes + mpm.surface), axis=1)] - mpm.nodes
    return mpm, simulation, faces, body



def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--frames", type=int, default=120)
    parser.add_argument("--dynamic", action="store_true")
    parser.add_argument("--sweeps", type=int, default=20)
    parser.add_argument("--inner", type=int, default=5)
    parser.add_argument("--normal-form", choices=("fb", "minmap"), default="fb")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    sim, simulation, triangles, body = make_scene(
        dynamic=args.dynamic, sweeps=args.sweeps, inner=args.inner, normal_form=args.normal_form
    )
    print("Built native FEM contact scene", flush=True)
    simulation.enable_graph()
    print("Captured complete unload/FEM-contact/load step", flush=True)
    positions, meshes, body_positions, rows = [], [], [], []
    start = time.monotonic()
    error = None
    for frame in range(args.frames + 1):
        try:
            if frame:
                for _ in range(4):
                    simulation.step()
                    # Check every physical step, not only rendered frames.
                    pz = float(sim.x.cpu().numpy()[:, 2].min())
                    top = float(
                        simulation.worlds[0].position_data[simulation.worlds[0].model.soft_vertex_count :, 2]
                        .cpu()
                        .numpy()
                        .max()
                    )
                    if pz < top - 5e-5:
                        raise RuntimeError(
                            f"Particle/slab penetration: {top - pz:.6g} m"
                        )
            state = sim.snapshot()
            surf = sim.embedding_state.positions.cpu().numpy().copy()
            rigid = (
                simulation.worlds[0].position_data[simulation.worlds[0].model.soft_vertex_count :].cpu().numpy().copy()
            )
            pose = simulation.worlds[0].body_snapshot()
            rows.append(
                dict(
                    frame=frame,
                    time_s=state["time"],
                    min_J=float(np.linalg.det(state["F"]).min()),
                    min_particle_z=float(state["x"][:, 2].min()),
                    min_surface_z=float(surf[:, 2].min()),
                    slab_top=float(rigid[:, 2].max()),
                    contacts=int(simulation.worlds[0].contact_history.control[1].item()),
                    body_velocity=pose["velocity"][0].tolist(),
                )
            )
            positions.append(state["x"])
            meshes.append(surf)
            body_positions.append(rigid)
            if frame % 20 == 0:
                print(rows[-1], flush=True)
        except RuntimeError as exc:
            error = str(exc)
            break
    np.savez_compressed(
        args.output / "trajectory.npz",
        q=np.array(positions),
        group=np.zeros(len(positions[0]), np.int32),
        dt=1 / 60,
        surface=np.array(meshes),
        triangles=triangles,
        body=np.array(body_positions),
        body_triangles=body.triangles,
    )
    meta = dict(
        case="mpm_lite_native_fem_contact",
        settings=asdict(sim.settings),
        material=asdict(sim.material),
        particles=len(sim.x),
        frames=args.frames,
        inner=args.inner,
        method=f"native joint LocalPCG / {args.normal_form} / DAT with MPM hexahedra",
        body_mode=body.mode,
        limitations=[
            "Elastic fixed-topology material surface",
            "Common DAT fraction per embedded MPM component",
            "No plasticity or fracture",
            "Performance not yet optimized",
        ],
    )
    (args.output / "run.json").write_text(json.dumps(meta, indent=2))
    report = dict(
        error=error,
        completed_frames=len(rows) - 1,
        rows=rows,
        wall_seconds=time.monotonic() - start,
        minimum_particle_clearance_m=min(
            r["min_particle_z"] - r["slab_top"] for r in rows
        ),
        particle_contact_pass=all(
            r["min_particle_z"] >= r["slab_top"] - 5e-5 for r in rows
        ),
    )
    (args.output / "report.json").write_text(json.dumps(report, indent=2))
    print({k: v for k, v in report.items() if k != "rows"}, flush=True)
    if error:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
