"""Drag a pressure plate across eight cloth layers with Hybrid DAT and global CCD."""

# ruff: noqa: E402
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from dataclasses import replace
from enjade import (
    BodyModel,
    ClothCfg,
    ContactSettings,
    JointModel,
    PlaneCfg,
    SceneCfg,
    ShellMaterial,
    Simulation,
    SimulationCfg,
    SolverSettings,
    TriangleMeshCfg,
)
from enjade.backend.aot.dispatch import artifact_directory
from enjade.execution.trajectory import RecordedJointTrajectory
from enjade.api.simulation import SolverComparison


def folded_sheet():
    """Keep the flat rest metric, including the short segments around each fold."""
    width = np.linspace(-0.04, 0.04, 9)
    x = np.tile(np.r_[width, width[::-1]], 4)
    z = 0.0008 + 0.00125 * (np.arange(len(x)) // len(width))
    y = np.linspace(-0.06, 0.06, 13)
    n = len(y)

    def strip(u, h):
        return np.column_stack((u.repeat(n), np.tile(y, len(u)), h.repeat(n))).astype(
            np.float32
        )

    folded = strip(x, z)
    arc = np.r_[0, np.hypot(np.diff(x), np.diff(z)).cumsum()]
    rest = strip(arc, np.full_like(z, 0.01))
    a = np.arange(len(folded)).reshape(-1, n)[:-1, :-1].ravel()
    triangles = np.vstack(
        [np.stack([a, a + n, a + 1], 1), np.stack([a + 1, a + n, a + n + 1], 1)]
    )
    return rest, folded, triangles.astype(np.int32), z[-1]


def box(height, *, fixed=False, plate=False):
    size = np.array([0.07, 0.11, 0.03] if plate else [0.04] * 3)
    mass = 1.0 if plate else 0.1
    points = np.array(list(np.ndindex(2, 2, 2)), np.float32) * 0.04 - 0.02
    points *= size / 0.04
    triangles = np.array(
        [
            [0, 1, 3],
            [0, 3, 2],
            [4, 6, 7],
            [4, 7, 5],
            [0, 4, 5],
            [0, 5, 1],
            [2, 3, 7],
            [2, 7, 6],
            [0, 2, 6],
            [0, 6, 4],
            [1, 5, 7],
            [1, 7, 3],
        ],
        np.int32,
    )
    inertia = np.diag((sum(size**2) - size**2) * mass / 12)
    return BodyModel(
        points,
        triangles,
        mass,
        inertia,
        mode="static" if fixed else "dynamic",
        translation=(0, 0, height),
    )


def run(hz, method, output, *, pcg_radius=0, pcg_neighbors=6):
    rest, folded, triangles, top = folded_sheet()
    material = ShellMaterial(
        young=1e5,
        poisson=0.3,
        thickness=0.0005,
        density=800,
        membrane_damping_time=0.002,
        bending_damping_time=0.01,
        bending_modulus=7.11e-7,
    )
    contact = ContactSettings(
        radius=0.0005,
        margin=0.001,
        soft_contact_width=0.0005,
        friction=1.6,
        plane_friction=0.7,
        rest_exclusion=0.001,
        capacity=32768,
    )
    sheet = SceneCfg(
        fem=ClothCfg(geometry=TriangleMeshCfg(vertices=rest, faces=triangles), material=material),
        contact=contact,
        planes={"floor": PlaneCfg()},
    )
    height = top + 0.001 + 0.015
    rotation = [2**-0.5, 0, 2**-0.5, 0]
    slide = JointModel(
        0,
        1,
        "prismatic",
        parent_position=[0, 0, -0.09],
        parent_quaternion=rotation,
        child_quaternion=rotation,
        kp=1200,
        kd=65,
        name="slide",
    )
    press = JointModel(
        1, 2, "prismatic", parent_position=[0, 0, height - 0.13], name="press"
    )
    model = replace(
        sheet,
        obstacles=[box(0.22, fixed=True), box(0.13), box(height, plate=True)],
        joints=[slide, press],
    ).to_model()
    solver = SolverSettings.mesh_hybrid(
        inner=10, record_dat_stats=True, pcg_radius=pcg_radius, pcg_neighbors=pcg_neighbors
    )
    if method == "ccd":
        solver = SolverSettings(
            inner=10,
            pcg_radius=pcg_radius,
            pcg_neighbors=pcg_neighbors,
            affine_bodies=True,
            linesearch=True,
            hybrid_dat_coordinates=None,
            comparison=SolverComparison(global_ccd=True),
            record_dat_stats=True,
        )
    cfg = SimulationCfg(dt=1 / hz, sweeps=5, solver=solver)
    sim = Simulation(model, cfg=cfg, cache_capacity=1048576)
    initial = sim.world.positions()
    initial[: len(folded)] = folded
    sim.world.set_kinematics(initial, np.zeros_like(initial))
    # Settle for 0.5 s, slide 60 mm in 0.75 s, then hold until 1.5 s.
    targets = 0.06 * np.clip(
        (np.arange(1, 3 * hz // 2 + 1) * (120 // hz) - 60) / 90, 0, 1
    )
    # Both commands are known up front. Keep the original zero velocity
    # targets and skip the initial sample in the exported frame sequence.
    commands = np.zeros((len(targets) + 1, 2), dtype=np.float32)
    commands[1:, 0] = targets
    motion = RecordedJointTrajectory(commands, update_velocity=False)
    run = sim.capture_run(controller=motion, record=len(targets))
    status = run.launch(len(targets)).result()
    if status["error"] or status["completed"] != len(targets):
        raise RuntimeError(f"Folded cloth run failed at {hz} Hz: {status}")
    positions = run.records[0].positions[1:].numpy()
    travel = (positions[-1, :, 0] - positions[hz // 2 - 1, :, 0]) * 1000
    result = dict(
        method=method,
        hz=hz,
        plate_mm=float(travel[-8:].mean()),
        cloth_mm=float(travel[: len(folded)].mean()),
    )
    print(
        f"{method.upper()} at {hz} Hz | plate {result['plate_mm']:.2f} mm | cloth {result['cloth_mm']:.2f} mm"
    )
    if output:
        np.savez(
            output / f"{method}.npz",
            positions=positions,
            initial=initial,
            rest=rest,
            triangles=triangles,
            targets=targets,
        )
        result.update(
            material=str(material),
            contact=str(contact),
            config=str(cfg),
            aot=[
                str(artifact_directory(k).resolve())
                for k in ("artifacts", "pcg_artifacts")
            ],
            counts=sim.dat_report().get("counts", []),
        )
        (output / f"{method}.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hz", type=int, choices=(30, 60, 120), default=30)
    parser.add_argument("--pcg-radius", type=int, choices=(0, 1, 2, 3), default=0,
                        help="Block Jacobi (0) or sparse inverse search radius (1 to 3)")
    parser.add_argument("--pcg-neighbors", type=int, choices=(6, 9), default=6)
    parser.add_argument("--method", choices=("dat", "ccd", "both"), default="both")
    parser.add_argument(
        "--output", type=Path, help="Save trajectories and settings in a new directory"
    )
    args = parser.parse_args()
    if (
        args.method != "dat"
        and not (artifact_directory() / "libuipc_accd.so").is_file()
    ):
        parser.error(
            "Build the optional enjade_libuipc_accd target or pass --method dat."
        )
    if args.output:
        args.output.mkdir(parents=True, exist_ok=False)
    for method in ("dat", "ccd") if args.method == "both" else (args.method,):
        run(args.hz, method, args.output, pcg_radius=args.pcg_radius, pcg_neighbors=args.pcg_neighbors)
