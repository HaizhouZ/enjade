"""Read assembled contact forces in a verified archived grasp replay."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np


def cpu(value):
    return value.detach().cpu().numpy().copy()


def main():
    ap = argparse.ArgumentParser(__doc__)
    ap.add_argument("snapshot", type=Path)
    ap.add_argument("directory", type=Path)
    ap.add_argument("--frames", nargs="+", type=int, default=[43, 60, 64])
    a = ap.parse_args()
    sys.path[:0] = [str(a.snapshot.resolve()), "scripts"]
    from vertex_lab.model import Model
    from vertex_lab.runtime import Simulation
    from vertex_lab.dual_state_local_pcg import install_dual_state_local_pcg

    model = Model.load(a.directory / "model.npz")
    report = json.loads((a.directory / "report.json").read_text())
    motion = np.load(a.directory / "motion.npz")
    saved = np.load(a.directory / "trajectory.npz")
    sim = Simulation(
        [model],
        dt=report["dt"],
        sweeps=report["outer"],
        cache_capacity=report["cache_capacity"],
    )
    install_dual_state_local_pcg(sim, report["inner"], residual_forwarding=report["rf"])
    sim.enable_graph()
    graph = sim.graph
    b, w = sim.runtime_batches[0], sim.worlds[0]
    local, dual = b.compact_local, b.nonlocal_step
    original = local._run
    frame = outer = 0
    rows = []
    arrays = dict(
        group=motion["group"][w.storage_order],
        public_ids=w.storage_order,
        rest=model.rest[w.storage_order],
        units_per_meter=model.units_per_meter,
    )
    group = arrays["group"]

    def observe(name, *args, **kw):
        nonlocal outer
        result = original(name, *args, **kw)
        if name != "contact_response":
            return result
        outer += 1
        if frame != min(a.frames) and outer not in (1, report["outer"]):
            return result
        v = local.values
        count = int(v.get("ContactCounts", b.storage["count"])[0, 1].item())
        slot = v["SlotRows"][0, :count].long()
        pack = {
            key: cpu(value[0, :, slot]).T
            for key, value in [
                ("ids", v["SlotIds"]),
                ("keys", b.contact_slots.tensors["keys"]),
                ("weights", v["SlotWeights"]),
                ("data", v["ContactData"]),
                ("state", v["SlotState"]),
                ("response", v["ContactResponse"]),
            ]
        }
        order = np.lexsort(pack["keys"].T[::-1])
        pack = {key: value[order] for key, value in pack.items()}
        pack["anchor"] = cpu(dual.anchor)[0]
        pack["trial"] = cpu(dual.trial)[0]
        ids, weights, data, response = [
            pack[k] for k in ("ids", "weights", "data", "response")
        ]
        relative = (
            pack["anchor"][np.maximum(ids, 0)] * (weights * (ids >= 0))[..., None]
        ).sum(1)
        separation = (relative * data[:, 3:6]).sum(1)
        margin = float(b.storage["settings"][0, 1].item())
        far = separation >= margin
        active = np.einsum("ij,ij->i", response[:, :3], data[:, 3:6]) > 0
        cloth = (group[np.maximum(ids, 0)] == 0) & (ids >= 0)
        cloth_weights = (weights * cloth).sum(1)
        row = dict(frame=frame, outer=outer, contacts=count, margin_model=margin)
        for label, mask in [
            ("all", np.ones(count, bool)),
            ("far", far),
            ("near", ~far),
        ]:
            row[label] = dict(
                count=int(mask.sum()),
                active=int((mask & active).sum()),
                cloth_force_N=(
                    (response[mask, :3] * cloth_weights[mask, None]).sum(0)
                    / model.units_per_meter
                ).tolist(),
                sum_force_norm_N=float(
                    np.linalg.norm(response[mask, :3], axis=1).sum()
                    / model.units_per_meter
                ),
                max_force_N=float(
                    np.linalg.norm(response[mask, :3], axis=1).max(initial=0)
                    / model.units_per_meter
                ),
            )
        pack["far"] = far
        for key, value in pack.items():
            arrays[f"f{frame}_o{outer}_{key}"] = value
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
            print(frame, rows[-1], flush=True)
    np.savez_compressed(a.directory / "closing-contact-rows.npz", **arrays)
    (a.directory / "closing-contact-rows.json").write_text(
        json.dumps(dict(bitwise_replay=True, rows=rows), indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
