# ruff: noqa: E402
"""Real rigid/rigid, soft/rigid and plane contact, including graph replay."""

import argparse
import json
import sys
from pathlib import Path

sys.path[:0] = ["src", "tests/body", "tests/grasp"]
import numpy as np
from box_oracle import separating_gap
from check_rigid import box
from state_snapshot import restore, snapshot

from vertex_lab.model.body_model import rotation
from vertex_lab.model.scene import cloth
from vertex_lab.solver.runtime import SolverSettings
from vertex_lab.solver.runtime import Simulation


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--worlds", type=int, default=1)
    ap.add_argument("--frames", type=int, default=60)
    ap.add_argument("--soft", action="store_true")
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    m = cloth(
        3, size=0.025, height=0.12 if args.soft else 2.0, pinned=False, ground=True
    )
    if not args.soft:
        m.data.particle_flags[:] = 0
    m.contact.capacity = 1024
    m.contact.stiffness = 1600
    m.contact.beta = 1000
    dynamic = box(center=(0, 0, 0.075))
    dynamic.velocity[0] = 0.0
    fixed = box("static", center=(0, 0, 0.02))
    m = m.with_bodies([dynamic, fixed])
    sim = Simulation(
        [m.clone() for _ in range(args.worlds)],
        dt=1 / 120,
        sweeps=10,
        cache_capacity=16384,
    )
    sim.install_pcg(SolverSettings(inner=5, residual_forwarding=True))
    sim.enable_graph()
    saved = snapshot(sim)
    paths = []
    peak_body_contacts = 0
    peak_soft_contacts = 0
    for frame in range(args.frames):
        sim.step()
        paths.append(np.stack([w.body_pose.numpy() for w in sim.worlds]))
        for w in sim.worlds:
            contacts = w.contact_snapshot()
            ids = contacts["ids"][contacts["keys"][:, 0] >= 0]
            if len(ids):
                owners = np.where(
                    ids >= 0,
                    w.model.data.vertex_body.numpy()[np.maximum(ids, 0)],
                    -2,
                )
                peak_body_contacts = max(
                    peak_body_contacts,
                    int(np.sum(np.all((owners >= 0) | (ids < 0), axis=1))),
                )
                peak_soft_contacts = max(
                    peak_soft_contacts,
                    int(
                        np.sum(np.any((owners == -1) & (ids >= 0), axis=1) & np.any(owners >= 0, axis=1))
                    ),
                )
    result_positions = [w.position_data.clone() for w in sim.worlds]
    result_poses = [w.body_pose.clone() for w in sim.worlds]
    restore(sim, saved)
    first_difference = None
    max_pose_error = 0.0
    for frame in range(args.frames):
        sim.step()
        actual = np.stack([w.body_pose.numpy() for w in sim.worlds])
        error = float(np.max(np.abs(actual - paths[frame])))
        max_pose_error = max(max_pose_error, error)
        if error and first_difference is None:
            first_difference = frame
    print(
        dict(first_replay_difference=first_difference, max_pose_error=max_pose_error),
        flush=True,
    )
    assert all(
        np.array_equal(w.position_data.numpy(), q.numpy())
        and np.array_equal(w.body_pose.numpy(), p.numpy())
        for w, q, p in zip(sim.worlds, result_positions, result_poses)
    ), "graph replay nondeterministic"
    min_gap, min_floor = float("inf"), float("inf")
    for poses in paths:
        for pose in poses:
            points = [
                body.points @ rotation(p[3:]).T + p[:3]
                for body, p in zip(m.bodies, pose)
            ]
            gap = separating_gap(points, [rotation(p[3:]) for p in pose])
            min_gap = min(min_gap, gap)
            min_floor = min(min_floor, points[0][:, 2].min())
    print(
        dict(
            min_sat_gap=min_gap,
            min_floor=min_floor,
            final_pose=[p.cpu().tolist() for p in result_poses],
        ),
        flush=True,
    )
    assert min_gap >= -2e-6, min_gap
    assert min_floor >= -2e-6, min_floor
    assert peak_body_contacts > 0, "No rigid-rigid physical contact was formed"
    if args.soft:
        assert peak_soft_contacts > 0, "No soft-rigid physical contact was formed"
    assert all(
        np.array_equal(sim.worlds[0].body_pose.numpy(), w.body_pose.numpy())
        for w in sim.worlds
    ), "identical worlds diverged"
    result = dict(
        status="pass",
        frames=args.frames,
        worlds=args.worlds,
        soft=args.soft,
        min_rigid_gap=float(min_gap),
        min_floor_height=float(min_floor),
        peak_body_contacts=peak_body_contacts,
        peak_soft_contacts=peak_soft_contacts,
        final_pose=[p.cpu().tolist() for p in result_poses],
        deterministic=True,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2))
    np.savez_compressed(
        args.output.with_suffix(".npz"),
        poses=np.array(paths),
        positions=np.stack([x.numpy() for x in result_positions]),
    )
    print({k: v for k, v in result.items() if k != "final_pose"})


if __name__ == "__main__":
    main()
