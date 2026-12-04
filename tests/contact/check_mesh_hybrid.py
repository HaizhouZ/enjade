"""Small non-Franka public-API mesh Hybrid DAT smoke check."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys

sys.path[:0] = ["src", "tests/body"]
import numpy as np
from check_rigid import box
from vertex_lab.aot.dispatch import artifact_directory, runtime_library
from vertex_lab.model.joints import JointModel
from vertex_lab.model.scene import cloth
from vertex_lab.solver.runtime import Simulation, SolverSettings


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--frames", type=int, default=20)
    args = parser.parse_args()
    if args.frames < 1:
        parser.error("--frames must be positive")
    args.output.mkdir(parents=True, exist_ok=False)

    model = cloth(9, size=0.4, height=0.10, pinned=True)
    bodies = [box(center=(-0.04, 0, 0.16)), box(center=(0.04, 0, 0.16), angular=(0, 0, 0.2))]

    joint = JointModel(0, 1, "revolute", parent_position=[0.04, 0, 0],
                       child_position=[-0.04, 0, 0])
    model = model.with_bodies(bodies).with_joints([joint])
    model.contact.capacity = 4096
    model.save(args.output / "model.npz")
    settings = SolverSettings.mesh_hybrid(record_dat_stats=True)
    sim = Simulation([model], dt=1 / 120, sweeps=5, cache_capacity=8192,
                     solver_options=settings)
    world = sim.worlds[0]
    initial_positions = world.positions().copy()
    initial_velocities = world.velocities().copy()
    np.savez_compressed(args.output / "initial.npz", positions=initial_positions,
                        velocities=initial_velocities)
    sim.enable_graph()
    for _ in range(args.frames):
        sim.step()
    positions = world.positions()
    assert np.isfinite(positions).all(), "Non-finite positions"
    dat = sim.dat_report()
    assert dat["joint_columns"] == 2
    assert dat["intermediate_block_jacobi_sweeps"] == 8
    assert dat["final_rows"] > 0
    report = dict(frames=args.frames, dt=sim.dt, sweeps=sim.sweeps,
                  settings=asdict(settings), dat=dat,
                  model="9x9 cloth with two dynamic mesh boxes and one revolute joint",
                  native_artifacts=str(runtime_library().directory.resolve()),
                  hybrid_search_artifact=str((artifact_directory() / "solver__hybrid_dat_search.so").resolve()),
                  pcg_artifacts=str(artifact_directory("pcg_artifacts").resolve()))
    np.savez_compressed(args.output / "final.npz", positions=positions,
                        velocities=world.velocities())
    (args.output / "report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
