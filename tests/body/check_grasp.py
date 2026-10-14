# ruff: noqa: E402
"""Two dynamic objects grasped and lifted by two kinematic rigid fingers."""

import argparse
import json
from pathlib import Path
import sys

sys.path[:0] = ["src", "tests/body", "tests/grasp"]
import numpy as np
from check_rotation_contact import cuboid
from state_snapshot import snapshot, restore
from vertex_lab.model.model import Model
from vertex_lab.solver.runtime import Simulation
from vertex_lab.solver.dual_state_local_pcg import install_dual_state_local_pcg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--worlds", type=int, default=1)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--replay", action="store_true")
    ap.add_argument("--outer", type=int, default=10)
    ap.add_argument("--half-span", type=float, default=0.0319)
    a = ap.parse_args()
    bodies = [
        cuboid([0.02, 0.02, 0.02], [0, y, 0.021], "dynamic") for y in (-0.03, 0.03)
    ]
    bodies += [
        cuboid([0.01, 0.07, 0.025], [x, 0, 0.026], "kinematic") for x in (-0.06, 0.06)
    ]
    model = Model.mesh([], bodies=bodies, planes=[(0, 0, 1, 0)])
    model.contact.capacity = 4096
    model.contact.stiffness = 1600
    model.contact.beta = 1000
    model.contact.friction = 1.0
    sim = Simulation(
        [model.clone() for _ in range(a.worlds)],
        dt=1 / 120,
        sweeps=a.outer,
        cache_capacity=32768,
    )
    install_dual_state_local_pcg(sim, 5, residual_forwarding=True)
    sim.enable_graph()
    saved = snapshot(sim) if a.replay else None
    poses, forces, hold_forces = [], [], []
    for f in range(180):
        close = min(1.0, f / 40)
        lift = min(1.0, max(0.0, (f - 60) / 80)) * 0.1
        for world in sim.worlds:
            for body, sign in [(2, -1), (3, 1)]:
                world.set_body_target(
                    body,
                    [
                        sign * (0.06 + (a.half_span - 0.06) * close),
                        0,
                        0.026 + lift,
                    ],
                    [1, 0, 0, 0],
                )
        sim.step()
        poses.append(np.stack([w.body_pose.cpu().numpy() for w in sim.worlds]))
        forces.append([len(w.contact_snapshot()["ids"]) for w in sim.worlds])
        if f >= 160:
            totals = []
            for batch in sim.runtime_batches:
                slots = batch.contact_slots.tensors
                # PCG overwrites ContactResponse[:3] with matrix actions. The
                # completed AL multipliers retain the actual force estimate.
                response = slots["state"].cpu().numpy()
                for wi, world in enumerate(batch.worlds):
                    # After final DAT, public search counts are cleared. Stable
                    # slots retain the last force rows for diagnostic export.
                    count = int(slots["control"][wi, 1])
                    rows = slots["rows"][wi, :count].cpu().numpy()
                    keys = slots["keys"][wi].cpu().numpy()[:, rows]
                    rows = rows[np.lexsort((keys[2], keys[1], keys[0]))]
                    ids = slots["ids"][wi].cpu().numpy()[:, rows].T
                    weights = slots["weights"][wi].cpu().numpy()[:, rows].T
                    owner = world.model.data["vertex_body"][ids]
                    relative = response[wi, :3, :][:, rows].T
                    totals.append(
                        [
                            np.sum(
                                np.sum(weights * (owner == body), axis=1)[:, None]
                                * relative,
                                axis=0,
                            )
                            for body in range(2)
                        ]
                    )
            hold_forces.append(totals)
    poses = np.array(poses)
    heights = poses[-20:, :, :2, 2]
    identical = all(np.array_equal(poses[:, 0], poses[:, w]) for w in range(a.worlds))
    replay_error = None
    if saved is not None:
        restore(sim, saved)
        replay_error = 0.0
        for f in range(180):
            close = min(1.0, f / 40)
            lift = min(1.0, max(0.0, (f - 60) / 80)) * 0.1
            for world in sim.worlds:
                for body, sign in [(2, -1), (3, 1)]:
                    world.set_body_target(
                        body,
                        [sign * (0.06 + (a.half_span - 0.06) * close), 0, 0.026 + lift],
                        [1, 0, 0, 0],
                    )
            sim.step()
            actual = np.stack([w.body_pose.cpu().numpy() for w in sim.worlds])
            replay_error = max(replay_error, float(np.max(np.abs(actual - poses[f]))))
    result = dict(
        analytic=a.analytic,
        outer=a.outer,
        worlds=a.worlds,
        identical_worlds=identical,
        cross_world_pose_max_abs=float(np.max(np.abs(poses - poses[:, :1]))),
        replay_pose_max_abs=replay_error,
        jaw_gap_m=2 * (a.half_span - 0.01),
        frames=180,
        min_hold_com_height_m=float(heights.min()),
        passed=bool(heights.min() > 0.09),
        peak_contacts=int(np.max(forces)),
        mean_hold_contact_force_N=np.mean(hold_forces, axis=0).tolist(),
    )
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(result, indent=2))
    np.savez_compressed(
        a.output.with_suffix(".npz"),
        poses=poses,
        contacts=forces,
        hold_forces=hold_forces,
    )
    print(result)
    if a.replay:
        assert replay_error == 0, "Graph replay was not bitwise deterministic"
    assert result["passed"], "Both objects must remain lifted during hold"


if __name__ == "__main__":
    main()
