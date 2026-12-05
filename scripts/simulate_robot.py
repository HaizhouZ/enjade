"""Run a URDF robot with the native coupled PCG/RF and DAT solver."""

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np
from enjade.model.robot import load_urdf
from enjade.solver.runtime import Simulation, SimulationCfg
from enjade.solver.dual_state_local_pcg import install_dual_state_local_pcg


def main():
    ap = argparse.ArgumentParser(__doc__)
    ap.add_argument("urdf", type=Path)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--target", action="append", default=[], metavar="JOINT=VALUE")
    ap.add_argument("--kp", type=float, default=20)
    ap.add_argument("--kd", type=float, default=1)
    ap.add_argument("--frames", type=int, default=120)
    ap.add_argument("--worlds", type=int, default=1)
    ap.add_argument("--outer", type=int, default=20)
    ap.add_argument("--inner", type=int, default=5)
    ap.add_argument("--dt", type=float, default=1 / 120)
    ap.add_argument("--floating-base", action="store_true")
    a = ap.parse_args()
    if (
        min(a.frames, a.worlds, a.outer, a.inner) < 1
        or not np.isfinite(a.dt)
        or a.dt <= 0
    ):
        ap.error("Invalid budget/dt")
    robot = load_urdf(a.urdf, fixed_base=not a.floating_base)
    for text in a.target:
        name, value = text.split("=", 1)
        if name not in robot.joint_ids:
            ap.error(f"Unknown actuated joint {name}")
        j = robot.joints[robot.joint_ids[name]]
        j.target = float(value)
        j.kp = a.kp
        j.kd = a.kd
        j.validate()
    model = robot.to_model()
    model.contact.capacity = 4096
    a.output.mkdir(parents=True, exist_ok=False)
    model.save(a.output / "model.npz")
    (a.output / "run.json").write_text(
        json.dumps(
            dict(
                urdf=str(a.urdf.resolve()),
                body_ids=robot.body_ids,
                joint_ids=robot.joint_ids,
                dt=a.dt,
                outer=a.outer,
                inner=a.inner,
                rf=True,
                worlds=a.worlds,
                frames=a.frames,
                limits=False,
            ),
            indent=2,
        )
        + "\n"
    )
    sim = Simulation(model, num_envs=a.worlds, cfg=SimulationCfg(dt=a.dt, sweeps=a.outer))
    install_dual_state_local_pcg(sim, a.inner, residual_forwarding=True)
    sim.enable_graph()
    poses = []
    coordinates = []
    residuals = []
    for f in range(a.frames):
        sim.step()
        poses.append([w.body_pose.cpu().numpy() for w in sim.worlds])
        snap = [w.joint_snapshot() for w in sim.worlds]
        coordinates.append([s.get("state", np.empty((0, 3))) for s in snap])
        residuals.append([s.get("anchor_residual", np.empty((0, 12))) for s in snap])
        if f % 30 == 29:
            print(
                f + 1,
                "max joint residual",
                float(np.max(np.abs(residuals[-1]), initial=0)),
                flush=True,
            )
    np.savez_compressed(
        a.output / "trajectory.npz",
        pose=poses,
        joint_state=coordinates,
        anchor_residual=residuals,
        dt=a.dt,
    )
    print(a.output)


if __name__ == "__main__":
    main()
