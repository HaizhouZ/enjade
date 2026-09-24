"""Exhaustive-search equivalence, changing bounds and adversarial hash collisions."""

import json
from pathlib import Path
import sys
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from vertex_lab.model import cloth
from vertex_lab.runtime import World, device
from vertex_lab.tile_runtime import make_detect, make_contacts
from vertex_lab.tile_history import make_history_index
from vertex_lab.packing import INT, FLOAT


def read_rows(w):
    a, b = map(int, w.count[:2].cpu().numpy())
    assert not int(w.count[2].item()), "Unexpected overflow"
    i, f = w.args[:2]
    start = w.header[INT["dat_candidates"]]
    dat = set(map(tuple, i[start : start + 5 * a].cpu().numpy().reshape(a, 5)))
    # Sparse apply must include every current DAT endpoint, exactly once.
    if w.sparse_apply:
        expected_members = {v for row in dat for v in row[1:]}
        member_count = int(i[24])
        start = w.header[INT["dat_vertices"]]
        members = i[start : start + member_count].cpu().tolist()
        assert len(members) == len(set(members))
        assert set(members) == expected_members
        start = w.header[INT["dat_mask"]]
        mask = i[start : start + w.n].cpu().numpy()
        assert set(np.flatnonzero(mask)) == expected_members
    keys = list(map(tuple, w.keys[:b].cpu().numpy()))
    assert len(keys) == len(set(keys))
    order = sorted(range(b), key=lambda x: keys[x])
    result = dict(dat=dat, keys=[keys[x] for x in order])
    for name, width in (
        ("contact_weights", 4),
        ("contact_normals", 3),
        ("contact_params", 7),
    ):
        start = w.header[FLOAT[name]]
        result[name] = (
            f[start : start + width * b].cpu().numpy().reshape(b, width)[order]
        )
    result["lam"] = w.args[5][:b].cpu().numpy()[order]
    result["k"] = w.args[6][:b].cpu().numpy()[order]
    return result


def run():
    model = cloth(5)
    model.contact.capacity = 4096
    w = World(model, sparse_apply=True)
    detectors = [
        make_detect(
            w.n,
            len(model.data["tri_indices"]),
            len(model.data["edge_indices"]),
            len(model.planes),
            w.ni,
            w.nf,
            w.cap,
            kind,
        )
        for kind in range(3)
    ]
    rng = np.random.default_rng(717)
    original_history = w.contact_kernels["history"]
    linear_history = make_contacts(w.n, w.ni, w.nf, w.cap, "history", hashed=False)
    frames = 0
    for case in range(8):
        q = model.rest.copy()
        q[:, :2] *= 0.08 if case % 2 else 1.0
        q += rng.normal(0, 0.004, q.shape).astype(np.float32)
        inertia = q + rng.normal(0, 0.015, q.shape).astype(np.float32)
        w.args[2].copy_(device(q))
        for key, values in [("inertia", inertia), ("old_q", q)]:
            start = w.header[FLOAT[key]]
            w.args[1][start : start + q.size].copy_(device(values.ravel()))
        for predict in (False, True):
            w.refresh(first=case % 2 == 0, predict=predict)
            actual = read_rows(w)
            # Run the retained exhaustive oracle directly, then initialize via linear history.
            w.count[:2].zero_()
            for kernel in detectors:
                kernel(
                    w.args[0],
                    w.args[1],
                    w.args[2],
                    w.rest,
                    w.planes,
                    w.count,
                    w.keys,
                    w.settings,
                    int(predict),
                )
            args = (
                w.args[0],
                w.args[1],
                w.count,
                w.keys,
                w.oldkeys,
                w.oldnormals,
                w.oldlam,
                w.oldk,
                w.oldcount,
                w.args[5],
                w.args[6],
                w.degrees,
                w.cursor,
                w.settings,
                int(case % 2 == 0),
                w.history_table,
            )
            for mode in ("clear", "history", "prefix", "scatter"):
                (linear_history if mode == "history" else w.contact_kernels[mode])(
                    *args
                )
            expected = read_rows(w)
            assert actual["dat"] == expected["dat"]
            assert actual["keys"] == expected["keys"]
            for name in (
                "contact_weights",
                "contact_normals",
                "contact_params",
                "lam",
                "k",
            ):
                np.testing.assert_array_equal(actual[name], expected[name])
            count = int(w.count[1].item())
            w.args[5][:count] = device(
                rng.normal(0, 0.1, (count, 3)).astype(np.float32)
            )
            w.args[6][:count] = device(
                rng.uniform(1000, 2000, count).astype(np.float32)
            )
            w.snapshot_history()
            frames += 1
    w.contact_kernels["history"] = original_history
    # All 64 keys hash to one bucket, with distinct complete identities.
    cap, size = 64, 128
    keys = np.array([[0, i * size, 0] for i in range(cap)], np.int32)
    table = torch.full((size,), cap, dtype=torch.int32, device="cuda")
    count = device([cap], torch.int32)
    status = device([0, 0, 0], torch.int32)
    kernel = make_history_index(cap, size)
    for repeat in range(5):
        table.fill_(cap)
        kernel(device(keys), count, table, status)
        slots = table.cpu().numpy()
        assert sorted(slots[slots < cap].tolist()) == list(range(cap))
        assert np.all(slots[:cap] < cap) and np.all(slots[cap:] == cap)
        assert int(status[2]) == 0
    return dict(
        exhaustive_equivalence_states=frames,
        geometry_and_history_exact=True,
        directed_dat=True,
        adversarial_hash_collisions=cap,
        hash_repeats=5,
    )


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
