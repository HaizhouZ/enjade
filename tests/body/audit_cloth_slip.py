# ruff: noqa: E402
"""Replay saved grasp inputs and measure material slip without changing physics."""

import argparse
import json
from pathlib import Path
import sys

sys.path[:0] = ["src", "scripts"]
import numpy as np
from grasp_input import sha256
from vertex_lab.model import Model
from vertex_lab.runtime import Simulation
from vertex_lab.dual_state_local_pcg import install_dual_state_local_pcg


def main():
    ap = argparse.ArgumentParser(__doc__)
    ap.add_argument("directory", type=Path)
    a = ap.parse_args()
    config = json.loads((a.directory / "run-config.json").read_text())
    for name, expected in config["saved_input_sha256"].items():
        assert sha256(a.directory / name) == expected
    model = Model.load(a.directory / "model.npz")
    motion = np.load(a.directory / "motion.npz")
    saved = np.load(a.directory / "trajectory.npz")
    budget = config["solver"]
    sim = Simulation(
        [model],
        dt=budget["dt"],
        sweeps=budget["outer"],
        cache_capacity=budget["cache_capacity"],
    )
    install_dual_state_local_pcg(
        sim, budget["inner"], residual_forwarding=budget["residual_forwarding"]
    )
    sim.enable_graph()
    world, batch = sim.worlds[0], sim.runtime_batches[0]
    scale = model.units_per_meter
    previous = world.positions().astype(float)
    rows, initial, initial_weight = [], None, None
    exports = {}
    for frame in range(1, 205):
        for body in (0, 1):
            world.set_body_target(
                body, motion["body_targets"][frame, body], [1, 0, 0, 0]
            )
        sim.step()
        q = world.positions().astype(float)
        assert np.array_equal(q, saved["q"][frame]), frame
        slots = batch.contact_slots.tensors
        count = int(slots["control"][0, 1])
        slot = slots["rows"][0, :count].cpu().numpy()
        ids = slots["ids"][0].cpu().numpy()[:, slot].T
        weights = slots["weights"][0].cpu().numpy()[:, slot].T
        data = slots["data"][0].cpu().numpy()[:, slot].T
        lam = slots["state"][0].cpu().numpy()[:, slot].T[:, :3] / scale
        response = (
            batch.compact_local.values["ContactResponse"][0]
            .cpu()
            .numpy()[:, slot]
            .T[:, :3]
            / scale
        )
        group = motion["group"][ids]
        mask = (group.min(1) == 0) & (group.max(1) > 0)
        ids, weights, data, lam, response, group = [
            x[mask] for x in (ids, weights, data, lam, response, group)
        ]
        normal = data[:, 3:6]
        fn = np.sum(lam * normal, axis=1)
        ft = lam - fn[:, None] * normal
        ratio = np.linalg.norm(ft, axis=1) / np.maximum(
            model.contact.friction * fn, 1e-30
        )
        relative = np.sum(weights[:, :, None] * (q[ids] - previous[ids]), axis=1)
        tangent = relative - np.sum(relative * normal, axis=1)[:, None] * normal
        slip = np.linalg.norm(tangent, axis=1) * 1000 / scale
        load = np.zeros(model.soft_vertex_count)
        for corner in range(4):
            valid = (group[:, corner] == 0) & (fn > 1e-6)
            np.add.at(load, ids[valid, corner], fn[valid] * abs(weights[valid, corner]))
        if frame == 108:
            initial = np.flatnonzero(load > 1e-6)
            initial_weight = load[initial] / load[initial].sum()
        row = dict(frame=frame, sides=[])
        for side in (1, 2):
            select = (group.max(1) == side) & (fn > 1e-6)
            f = fn[select]
            row["sides"].append(
                dict(
                    contacts=int(select.sum()),
                    normal_sum_N=float(f.sum()),
                    saturated_contacts=int(np.sum(ratio[select] > 0.99)),
                    saturated_load_fraction=float(
                        f[ratio[select] > 0.99].sum() / max(f.sum(), 1e-30)
                    ),
                    normal_weighted_friction_utilization=float(
                        np.sum(f * ratio[select]) / max(f.sum(), 1e-30)
                    ),
                    normal_weighted_tangent_step_mm=float(
                        np.sum(f * slip[select]) / max(f.sum(), 1e-30)
                    ),
                    friction_force_N=ft[select].sum(0).tolist(),
                )
            )
        if initial is not None:
            # These are fixed material IDs, not a changing closest-contact point.
            delta = q[initial] - saved["q"][108, initial]
            body_delta = saved["body_pose"][frame, :, :3].mean(0) - saved["body_pose"][
                108, :, :3
            ].mean(0)
            drift = (delta - body_delta) * 1000 / scale
            row.update(
                tracked_material_vertices=len(initial),
                tracked_relative_mean_mm=(initial_weight[:, None] * drift)
                .sum(0)
                .tolist(),
                tracked_relative_z_range_mm=[
                    float(drift[:, 2].min()),
                    float(drift[:, 2].max()),
                ],
                tracked_still_loaded=int(np.sum(load[initial] > 1e-6)),
                contact_material_rest_centroid_mm=(
                    load[:, None] * model.rest[: model.soft_vertex_count]
                )
                .sum(0)
                .tolist()
                if not load.sum()
                else (
                    (load[:, None] * model.rest[: model.soft_vertex_count]).sum(0)
                    / load.sum()
                    * 1000
                    / scale
                ).tolist(),
            )
        rows.append(row)
        if frame in (64, 108, 120, 132, 144, 156, 180, 204):
            exports[f"ids_{frame}"] = ids
            exports[f"weights_{frame}"] = weights
            exports[f"normal_{frame}"] = normal
            exports[f"lambda_{frame}"] = lam
            exports[f"response_{frame}"] = response
            exports[f"stiffness_{frame}"] = (
                slots["state"][0].cpu().numpy()[3, slot][mask]
            )
            exports[f"load_{frame}"] = load
            print(json.dumps(row), flush=True)
        previous = q
    np.savez_compressed(
        a.directory / "slip-contacts.npz", initial_material_ids=initial, **exports
    )
    (a.directory / "slip-audit.json").write_text(
        json.dumps(
            dict(replay_bitwise_equal=True, tracking_frame=108, rows=rows), indent=2
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
