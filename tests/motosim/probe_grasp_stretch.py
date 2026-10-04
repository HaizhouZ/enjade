# ruff: noqa: E402
"""Replay saved grasp and observe local stretch and its actual DAT limiters."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np

sys.path[:0] = ["src", "tests/motosim"]
from vertex_lab.model import Model
from vertex_lab.runtime import Simulation
from vertex_lab.dual_state_local_pcg import install_dual_state_local_pcg
from vertex_lab.fields import Field
from probe_dual_impact import cpu, contacts


def main():
    ap = argparse.ArgumentParser(__doc__)
    ap.add_argument("directory", type=Path)
    ap.add_argument("--frames", type=int, nargs="+", default=[128, 129, 130, 131, 151])
    ap.add_argument("--all-pairs", action="store_true")
    a = ap.parse_args()
    meta = json.loads((a.directory / "report.json").read_text())
    model = Model.load(a.directory / "model.npz")
    motion = dict(np.load(a.directory / "motion.npz"))
    saved = np.load(a.directory / "trajectory.npz")
    if model.units_per_meter != 100:
        raise ValueError("This original-grasp diagnostic expects its cm input")
    tri = model.data["tri_indices"]
    tri = tri[(motion["group"][tri] == 0).all(1)]
    edges = np.unique(
        np.sort(
            np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]]), axis=1
        ),
        axis=0,
    )
    rest = model.rest.astype(float)
    lengths = np.linalg.norm(rest[edges[:, 0]] - rest[edges[:, 1]], axis=1)
    for i, j in ((379, 380), (231, 306)):
        np.testing.assert_allclose(np.linalg.norm(rest[i] - rest[j]), 0.5)
    watched = np.array([231, 306, 379, 380, 382, 455, 456])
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
    dual, pcg = b.nonlocal_step, b.compact_local.pcg
    dat, v = dual.retained_dat, b.compact_local.values
    public = w.public_order
    internal = public[watched]
    arrays, rows = {}, []
    frame, outer = 0, 0
    orig_state, orig_refresh, orig_init = dual.state, dual.refresh, pcg.initialize
    row = None

    def geom(q):
        q = q.astype(float)
        s = np.linalg.norm(q[edges[:, 0]] - q[edges[:, 1]], axis=1) / lengths
        return dict(
            max_ratio=float(s.max()),
            max_edge=edges[s.argmax()].tolist(),
            edge_379_380=float(np.linalg.norm(q[379] - q[380]) / 0.5),
            edge_231_306=float(np.linalg.norm(q[231] - q[306]) / 0.5),
        )

    def refresh(first):
        nonlocal outer
        outer += 1
        orig_refresh(first)

    def initialize(*args):
        orig_init(*args)
        prefix = f"f{frame}_o{outer}"
        pack = contacts(v, b.contact_slots)
        use = np.isin(pack["ids"], internal).any(1)
        slots = v["SlotRows"][0, : len(use)].long()
        for key, value in pack.items():
            arrays[prefix + "_contact_" + key] = value[use]
        arrays[prefix + "_contact_gpu"] = cpu(v["ContactResponse"][0, :, slots]).T[use]
        arrays[prefix + "_rhs"] = cpu(pcg.residual)[:, :, 0][public]
        arrays[prefix + "_entry_trial"] = cpu(dual.trial)[0, public]

    def state(mode):
        nonlocal row
        prefix = f"f{frame}_o{outer}"
        if mode == "anchor_accept":
            q0, trial = cpu(dual.anchor)[0], cpu(dual.trial)[0]
            factors = cpu(b.args[4]).reshape(-1)
            ii = cpu(dat.dat_i)[0]
            nc, start = int(ii[Field.candidate_count]), int(ii[Field.dat_candidates])
            pairs = ii[start : start + 5 * nc].reshape(-1, 5)
            select = (
                np.ones(nc, dtype=bool)
                if a.all_pairs
                else np.isin(pairs[:, 1:], internal).any(1)
            )
            arrays[prefix + "_dat_pairs"] = pairs[select]
            arrays[prefix + "_dat_geometry"] = cpu(dat.geometry[0, :nc])[select]
            arrays[prefix + "_anchor0"] = q0[public]
            arrays[prefix + "_trial"] = trial[public]
            arrays[prefix + "_factors"] = factors[public]
            row = dict(
                frame=frame,
                outer=outer,
                anchor0=geom(q0[public]),
                trial=geom(trial[public]),
                factors=factors[internal].tolist(),
                watched=watched.tolist(),
                candidates=nc,
            )
            if outer:
                arrays[prefix + "_linear_residual"] = cpu(pcg.residual)[:, :, 0][public]
        orig_state(mode)
        if mode == "anchor_accept":
            anchor = cpu(dual.anchor)[0, public]
            arrays[prefix + "_anchor"] = anchor
            row["anchor"] = geom(anchor)
            rows.append(row)

    dual.state, dual.refresh, pcg.initialize = state, refresh, initialize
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
        np.testing.assert_array_equal(cpu(dual.trial)[0, public], saved["trial"][frame])
        if frame in a.frames:
            print(
                json.dumps(dict(frame=frame, bitwise_match=True, final=rows[-1])),
                flush=True,
            )
        elif frame % 25 == 0:
            print("replay", frame, flush=True)
    arrays["storage_order"] = w.storage_order
    arrays["public_order"] = public
    arrays["watched"] = watched
    arrays["dat_eps_gamma"] = np.array(
        [model.contact.dat_epsilon, model.contact.dat_gamma]
    )
    stem = "stretch-all-pairs" if a.all_pairs else "stretch-probe"
    np.savez_compressed(a.directory / (stem + ".npz"), **arrays)
    (a.directory / (stem + ".json")).write_text(json.dumps(rows, indent=2) + "\n")


if __name__ == "__main__":
    main()
