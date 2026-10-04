# ruff: noqa: E402
"""Observe the exact assembled contact response in saved moving-plane grasps."""

import argparse
import json
from pathlib import Path
import sys
import numpy as np

sys.path[:0] = ["src", "scripts", "tests/motosim"]
from moving_plane_dat import install
from vertex_lab.model import Model
from vertex_lab.runtime import Simulation
from vertex_lab.dual_state_local_pcg import install_dual_state_local_pcg
from probe_dual_impact import cpu, contacts, response
from run_persistence_ablation import install_variant


def main():
    ap = argparse.ArgumentParser(__doc__)
    ap.add_argument("directory", type=Path)
    ap.add_argument("--frames", type=int, nargs="+", default=[130, 150, 156, 165, 180])
    ap.add_argument("--label", default="contact-probe")
    a = ap.parse_args()
    path = a.directory
    install()
    if (path / "contact-ablation.json").exists():
        install_variant(
            json.loads((path / "contact-ablation.json").read_text())["mode"], path
        )
    model = Model.load(path / "model.npz")
    meta = json.loads((path / "report.json").read_text())
    motion = dict(np.load(path / "motion.npz"))
    saved = np.load(path / "trajectory.npz")
    sim = Simulation(
        [model],
        dt=meta["dt"],
        sweeps=meta["outer"],
        cache_capacity=meta["cache_capacity"],
    )
    install_dual_state_local_pcg(sim, meta["inner"], residual_forwarding=meta["rf"])
    sim.enable_graph()
    graph = sim.graph
    b, w = sim.runtime_batches[0], sim.worlds[0]
    dual, local = b.nonlocal_step, b.compact_local
    groups = motion["group"][w.storage_order]
    rest = model.rest[w.storage_order] / model.units_per_meter
    region = (
        (groups == 0)
        & (rest[:, 0] >= 0.24)
        & (rest[:, 0] <= 0.29)
        & (rest[:, 1] >= -0.1503)
        & (rest[:, 1] <= -0.0902)
    )
    original = local._run
    frame, outer = 0, 0
    rows = []

    def observe(name, *args, **kwargs):
        nonlocal outer
        result = original(name, *args, **kwargs)
        if name != "contact_response":
            return result
        outer += 1
        pack = contacts(local.values, b.contact_slots)
        q = cpu(dual.trial)[0].astype(float)
        normal, tangent, depth, fn = response(pack, q)
        ids, weights, data, state, episode = [
            pack[k] for k in ["ids", "weights", "data", "state", "episode"]
        ]
        slot = local.values["SlotRows"][0, : len(ids)].long()
        actual = cpu(local.values["ContactResponse"][0, :, slot]).T.astype(float)
        rel = np.sum(q[np.maximum(ids, 0)] * (weights * (ids >= 0))[:, :, None], axis=1)
        ns = np.sum(data[:, 3:6] * (rel - data[:, :3]), axis=1)
        active = fn > 0
        damped = active & (ns < 0)
        damping = (
            -episode[:, None]
            * data[:, 13, None]
            * np.minimum(ns, 0)[:, None]
            * data[:, 3:6]
            * active[:, None]
        )
        owners = groups[np.maximum(ids, 0)]
        cloth = (owners == 0) & (ids >= 0)
        touches = cloth.any(1)
        cloth_weight = (weights * cloth).sum(1)
        row = dict(
            frame=frame,
            outer=outer,
            slots=len(ids),
            eta_max=float(data[:, 13].max(initial=0)),
            force_oracle_max_error_model=float(
                np.abs(actual[:, :3] - normal - tangent - damping).max(initial=0)
            ),
        )
        for label, select in [
            ("all", np.ones(len(ids), bool)),
            ("cloth", touches),
            ("cloth_finger", touches & (owners > 0).any(1)),
            ("cloth_self", cloth.all(1)),
            ("closing_rear", (region[np.maximum(ids, 0)] & (ids >= 0)).any(1)),
        ]:
            choose = select
            un = choose & (~active)
            k = episode * state[:, 3]
            trace_weights = (weights**2).sum(1)
            curvature = actual[:, 3] * 3 + actual[:, 4]
            row[label] = dict(
                count=int(choose.sum()),
                zero_force=int(un.sum()),
                damped=int((choose & damped).sum()),
                episode_min=float(episode[choose].min(initial=1)),
                episode_mean=float(episode[choose].mean()) if choose.any() else 0,
                unloaded_normal_diagonal_sum=float(
                    (actual[un, 4] * trace_weights[un]).sum()
                ),
                total_contact_diagonal_sum=float(
                    (curvature[choose] * trace_weights[choose]).sum()
                ),
                unloaded_k_sum=float(k[un].sum()),
                damping_pair_force_sum_N=float(
                    np.linalg.norm(damping[choose], axis=1).sum()
                    / model.units_per_meter
                ),
                normal_pair_force_sum_N=float(fn[choose].sum() / model.units_per_meter),
                damping_cloth_force_N=(damping[choose] * cloth_weight[choose, None])
                .sum(0)
                .tolist(),
                total_cloth_force_N=(actual[choose, :3] * cloth_weight[choose, None])
                .sum(0)
                .tolist(),
                damping_pair_work_J=float(
                    (
                        -episode[choose]
                        * data[choose, 13]
                        * np.minimum(ns[choose], 0) ** 2
                        * active[choose]
                    ).sum()
                    / model.units_per_meter**2
                ),
            )
            for key in ["damping_cloth_force_N", "total_cloth_force_N"]:
                row[label][key] = (
                    np.array(row[label][key]) / model.units_per_meter
                ).tolist()
        rows.append(row)
        return result

    local._run = observe
    for frame in range(1, max(a.frames) + 1):
        outer = 0
        sim.graph = None if frame in a.frames else graph
        target = model.rest.copy()
        for side in (1, 2):
            target[motion["group"] == side] += (
                motion["targets"][frame, side - 1] - motion["targets"][0, side - 1]
            )
        w.set_targets(target)
        sim.step()
        np.testing.assert_array_equal(w.positions(), saved["q"][frame])
        np.testing.assert_array_equal(
            cpu(dual.trial)[0, w.public_order], saved["trial"][frame]
        )
        if frame in a.frames:
            print(frame, "bitwise replay", rows[-1]["cloth"], flush=True)
    (path / (a.label + ".json")).write_text(
        json.dumps(dict(frames=a.frames, bitwise_replay=True, rows=rows), indent=2)
        + "\n"
    )


if __name__ == "__main__":
    main()
