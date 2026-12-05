# ruff: noqa: E402
"""Free-base internal actuation, continuous angle state and accepted momentum."""

import sys

sys.path[:0] = ["src", "tests/robot"]
import argparse
import json
from pathlib import Path

import numpy as np
from check_chain import model

from enjade.solver.runtime import SolverSettings
from enjade.solver.runtime import Simulation, SimulationCfg


def main():
    ap = argparse.ArgumentParser(__doc__)
    # This momentum-accuracy check uses 10 inner iterations. At 5, the same
    # scenario has a recorded 29.77 um COM drift and fails the 20 um criterion.
    ap.add_argument("--inner", type=int, default=10)
    ap.add_argument(
        "--output", type=Path, default=Path("results/robot-articulation/floating.json")
    )
    args = ap.parse_args()
    m = model()
    m.joints = m.joints[1:]
    j = m.joints[0]
    j.kp = 0
    j.kd = 0.02
    j.target_velocity = 5
    sim = Simulation(m, cfg=SimulationCfg(dt=1 / 120, sweeps=20, gravity=(0, 0, 0), solver=SolverSettings(inner=args.inner, residual_forwarding=True)), cache_capacity=4096,
                     )
    sim.enable_graph()
    w = sim.worlds[0]
    initial = np.average(
        np.array([b.translation for b in m.bodies]),
        axis=0,
        weights=[b.mass for b in m.bodies],
    )
    max_com = 0.0
    max_constraint = 0.0
    angles = []
    for frame in range(180):
        sim.step()
        s = w.joint_snapshot()
        poses = w.body_pose.numpy()
        com = np.average(poses[:, :3], axis=0, weights=[b.mass for b in m.bodies])
        max_com = max(max_com, float(abs(com - initial).max()))
        max_constraint = max(max_constraint, float(abs(s["anchor_residual"]).max()))
        angles.append(float(s["state"][0, 0]))
    # Swap a live velocity drive to pure internal effort; both endpoints remain dynamic.
    w.set_joint_control(0, kd=0, effort=0.01)
    for _ in range(10):
        sim.step()
    assert np.isfinite(w.body_pose.numpy()).all()
    passed = bool(
        max_com < 2e-5
        and max_constraint < 2e-4
        and angles[-1] > 2 * np.pi
        and np.max(abs(np.diff(angles))) < 0.1
    )
    result = dict(
        status="pass" if passed else "fail",
        inner=args.inner,
        frames=190,
        max_com_error_m=max_com,
        max_anchor_constraint_m=max_constraint,
        unwrapped_angle_rad=angles[-1],
        velocity_and_effort_drive=True,
    )
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(result)
    assert passed, result


if __name__ == "__main__":
    main()
