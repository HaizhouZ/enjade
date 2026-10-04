"""Read-only per-stage ground acceptance audit; assert archived trajectory replay."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np


def cpu(x):
    return x.detach().cpu().numpy().copy()


def main():
    ap = argparse.ArgumentParser(__doc__)
    ap.add_argument("snapshot", type=Path)
    ap.add_argument("directory", type=Path)
    ap.add_argument("--frames", type=int, nargs="+", default=[42, 43, 44, 50, 64, 80])
    a = ap.parse_args()
    sys.path[:0] = [str(a.snapshot.resolve()), "scripts"]
    from vertex_lab.model import Model
    from vertex_lab.runtime import Simulation
    from vertex_lab.dual_state_local_pcg import install_dual_state_local_pcg
    from vertex_lab.fields import Field

    m = Model.load(a.directory / "model.npz")
    meta = json.loads((a.directory / "report.json").read_text())
    motion = np.load(a.directory / "motion.npz")
    saved = np.load(a.directory / "trajectory.npz")
    sim = Simulation(
        [m], dt=meta["dt"], sweeps=meta["outer"], cache_capacity=meta["cache_capacity"]
    )
    install_dual_state_local_pcg(sim, meta["inner"], residual_forwarding=meta["rf"])
    sim.enable_graph()
    graph = sim.graph
    b, w = sim.runtime_batches[0], sim.worlds[0]
    dual, local = b.nonlocal_step, b.compact_local
    layout, v = local.layout, local.values
    orig_state = dual.state
    frame = outer = 0
    units = m.units_per_meter
    groups = motion["group"][w.storage_order]
    cloth = groups == 0
    rest = m.rest[w.storage_order] / units
    roi = (
        cloth
        & (rest[:, 0] >= 0.24)
        & (rest[:, 0] <= 0.29)
        & (rest[:, 1] >= -0.1503)
        & (rest[:, 1] <= -0.0902)
    )
    rows = []
    arrays = dict(group=groups, rest=rest, public_ids=w.storage_order, roi=roi)

    def state(mode):
        nonlocal outer
        if mode == "anchor_accept":
            f = cpu(b.args[1]).reshape(-1)
            ref = f[
                layout[Field.reference] : layout[Field.reference] + 3 * w.n
            ].reshape(-1, 3)
            d = cpu(b.args[3]).reshape(-1, 3)
            mesh = cpu(b.args[4]).reshape(-1)
            table = cpu(v["PlaneTable"])[0]
            caps = np.ones(w.n)
            gamma = float(f[layout[Field.dat_gamma]])
            for t in table:
                gap = ref.astype(float) @ t[:3].astype(float) - t[7]
                closing = -(d.astype(float) @ t[:3].astype(float))
                root = np.divide(gap, closing, out=np.ones(w.n), where=closing > 0)
                c = np.where(
                    gap < 0,
                    0,
                    np.where(
                        closing > gap,
                        np.clip(np.minimum(gamma * root, root - 1e-3), 0, 1),
                        1,
                    ),
                )
                caps = np.minimum(caps, c)
            actual_before = cpu(dual.anchor)[0]
        orig_state(mode)
        if mode == "anchor_accept":
            anchor = cpu(dual.anchor)[0]
            accepted = anchor - ref
            proposed = d * mesh[:, None]
            lost = proposed - accepted
            row = dict(frame=frame, outer=outer, gamma=gamma)
            for label, mask in [
                ("cloth", cloth),
                ("roi", roi),
                ("left", groups == 1),
                ("right", groups == 2),
            ]:
                row[label] = dict(
                    plane_stricter_count=int(((caps < mesh - 1e-6) & mask).sum()),
                    ground_crossing_count=int(
                        ((ref[:, 2] + proposed[:, 2] < 0) & mask).sum()
                    ),
                    cap_min=float(caps[mask].min()),
                    tangential_lost_max_mm=float(
                        np.linalg.norm(lost[mask, :2], axis=1).max() * 1000 / units
                    ),
                    lost_max_mm=float(
                        np.linalg.norm(lost[mask], axis=1).max() * 1000 / units
                    ),
                    trial_anchor_max_mm=float(
                        np.linalg.norm(
                            cpu(dual.trial)[0, mask] - anchor[mask], axis=1
                        ).max()
                        * 1000
                        / units
                    ),
                    anchor_z_min_mm=float(anchor[mask, 2].min() * 1000 / units),
                    changed_anchor_max_mm=float(
                        np.linalg.norm(anchor[mask] - actual_before[mask], axis=1).max()
                        * 1000
                        / units
                    ),
                )
            rows.append(row)
            prefix = f"f{frame}_o{outer}_"
            for key, x in dict(
                ref=ref,
                d=d,
                mesh=mesh,
                cap=caps,
                anchor=anchor,
                trial=cpu(dual.trial)[0],
                table=table,
            ).items():
                arrays[prefix + key] = x
            outer += 1

    dual.state = state
    for frame in range(1, max(a.frames) + 1):
        outer = 0
        sim.graph = None if frame in a.frames else graph
        target = m.rest.copy()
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
            print(frame, "bitwise replay", flush=True)
    np.savez_compressed(a.directory / "ground-acceptance.npz", **arrays)
    (a.directory / "ground-acceptance.json").write_text(
        json.dumps(dict(bitwise_replay=True, rows=rows), indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
