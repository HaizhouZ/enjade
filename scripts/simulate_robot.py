"""Run a URDF robot with the native coupled PCG/RF and DAT solver."""

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np
from enjade import SceneCfg, URDFCfg
from enjade.api.simulation import Simulation, SimulationCfg, SolverSettings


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
    model = SceneCfg(robot=URDFCfg(path=a.urdf, fixed_base=not a.floating_base)).to_model()
    for text in a.target:
        name, value = text.split("=", 1)
        if name not in model.joint_names:
            ap.error(f"Unknown actuated joint {name}")
        j = model.joints[model.joint_id(name)]
        j.target = float(value)
        j.kp = a.kp
        j.kd = a.kd
        j.validate()
    model.contact.capacity = 4096
    a.output.mkdir(parents=True, exist_ok=False)
    model.save(a.output / "model.npz")
    (a.output / "run.json").write_text(
        json.dumps(
            dict(
                urdf=str(a.urdf.resolve()),
                body_ids={n: model.body_id(n) for n in model.body_names},
                joint_ids={n: model.joint_id(n) for n in model.joint_names},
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
    cfg = SimulationCfg(
        dt=a.dt, sweeps=a.outer,
        solver=SolverSettings(inner=a.inner, residual_forwarding=True),
    )
    sim = Simulation(model, num_envs=a.worlds, cfg=cfg)
    sim.enable_graph()
    poses = []
    coordinates = []
    residuals = []
    for f in range(a.frames):
        sim.step()
        poses.append([w.body_pose.numpy() for w in sim.worlds])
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
