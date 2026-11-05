"""Production zero-start DAT regression: gripping, wall impact and retreat."""

# ruff: noqa: E402
import argparse
import json
import sys
from pathlib import Path

sys.path[:0] = ["src", "tests/performance", "tests/body", "tests/motosim"]
import numpy as np
from box_oracle import separating_gap
from check_rotation_contact import cuboid
from probe_dat_grasp_cause import Trace

from vertex_lab.solver.runtime import SolverSettings
from vertex_lab.model.body_model import rotation
from vertex_lab.model.scene import Model
from vertex_lab.solver.runtime import Simulation


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--passes", type=int, default=2)
    parser.add_argument("--frames", type=int, default=300)
    parser.add_argument("--speed", type=float, default=0.3)
    parser.add_argument("--retreat-frame", type=int, default=230)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    bodies = [cuboid([0.02, 0.02, 0.02], [0, 0, 0.021], "dynamic")]
    bodies += [
        cuboid([0.01, 0.03, 0.025], [x, 0, 0.026], "kinematic") for x in (-0.06, 0.06)
    ]
    bodies += [cuboid([0.01, 0.06, 0.1], [0.16, 0, 0.1], "static")]
    model = Model.mesh([], bodies=bodies, planes=[(0, 0, 1, 0)])
    model.contact.capacity = 4096
    model.contact.stiffness = 1600
    model.contact.beta = 1000
    model.contact.friction = 1
    model.save(args.output / "model.npz")
    sim = Simulation(
        [model],
        dt=1 / 120,
        sweeps=5,
        cache_capacity=16384,
        solver_options=SolverSettings(
            inner=10,
            residual_forwarding=True,
            linesearch=False,
            dat_max_passes=args.passes,
        ),
    )
    observer = Trace(sim)
    sim.enable_graph()
    diagnostics, poses = [], [sim.worlds[0].body_pose.numpy()]
    failure = None
    for frame in range(1, args.frames + 1):
        f = frame - 1
        close = min(1.0, f / 40)
        lift = min(1.0, max(0, (f - 60) / 80)) * 0.1
        travel_frames = max(0, f - 180)
        if args.retreat_frame:
            travel_frames = max(
                0, min(travel_frames, 2 * (args.retreat_frame - 180) - travel_frames)
            )
        horizontal = args.speed * travel_frames / 120
        for b, sign in [(1, -1), (2, 1)]:
            sim.worlds[0].set_body_target(
                b,
                [horizontal + sign * (0.06 - 0.0281 * close), 0, 0.026 + lift],
                [1, 0, 0, 0],
            )
        try:
            sim.step()
        except RuntimeError as exc:
            failure = str(exc)
        records = []
        accepted = observer.extra["body_after"].numpy()[:, 0]
        for step, pose in enumerate(accepted):
            rotations = [rotation(p[3:]) for p in pose]
            points = [
                b.points @ r.T + p[:3] for b, r, p in zip(bodies, rotations, pose)
            ]
            pairs = [(0, 1), (0, 2), (2, 3)]
            gaps = [
                separating_gap([points[i], points[j]], [rotations[i], rotations[j]])
                for i, j in pairs
            ]
            records.append(dict(frame=frame, acceptance=step, sat_gaps_m=gaps))
        diagnostics.extend(records)
        poses.append(sim.worlds[0].body_pose.numpy())
        if frame % 30 == 0 or failure:
            print(
                frame,
                "min_gap_mm",
                min(min(r["sat_gaps_m"]) for r in records) * 1000,
                "poses",
                poses[-1][:, :3].tolist(),
                "failure",
                failure,
                flush=True,
            )
        if failure:
            break
    np.savez_compressed(
        args.output / "trajectory.npz", poses=np.array(poses), dt=1 / 120
    )
    (args.output / "diagnostics.json").write_text(json.dumps(diagnostics, indent=2))
    report = dict(
        start="zero",
        passes=args.passes,
        frame=frame,
        failure=failure,
        speed_m_s=args.speed,
        retreat_frame=args.retreat_frame,
        min_gap_m=min(min(r["sat_gaps_m"]) for r in diagnostics),
    )
    (args.output / "report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report), flush=True)
    assert failure is None, failure
    assert report["min_gap_m"] >= -1e-7, report


if __name__ == "__main__":
    main()
