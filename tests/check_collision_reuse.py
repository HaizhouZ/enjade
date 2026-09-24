# ruff: noqa: E402
"""Coverage, invalidation and exact local DAT gates for collision reuse."""

import json
from pathlib import Path
import sys
import numpy as np
import torch

sys.path[:0] = [
    str(Path(__file__).resolve().parents[1] / p) for p in ("src", "scripts")
]
from vertex_lab.model import Model, cloth
from vertex_lab.runtime import Simulation, device
from vertex_lab.packing import FLOAT, INT
from vertex_lab.tile_worlds import make_world_stage
from vertex_lab.local_dat import LocalDAT
from check_query_layout import rows
from throughput import Work


def compare(a, b):
    ra, rb = rows(a), rows(b)
    assert ra[:2] == rb[:2], (len(ra[0]), len(rb[0]), set(ra[0]) ^ set(rb[0]))
    for x, y in zip(ra[2], rb[2]):
        np.testing.assert_array_equal(x, y)
    for key, value in zip(("lam", "k"), (5, 6)):
        ma = {
            tuple(k): v
            for k, v in zip(
                a.keys[: len(ra[1])].cpu().numpy(), a.args[value].cpu().numpy()
            )
        }
        mb = {
            tuple(k): v
            for k, v in zip(
                b.keys[: len(rb[1])].cpu().numpy(), b.args[value].cpu().numpy()
            )
        }
        for identity in ma:
            np.testing.assert_array_equal(ma[identity], mb[identity], err_msg=key)
    return len(ra[0])


def native():
    result = []
    m = Model.load("data/original-grasp-v3/model.npz")
    base, reuse = (
        Simulation([m], search_reuse=False, local_dat=False),
        Simulation([m], search_reuse=True),
    )
    for frame in (56, 110, 156):
        a = dict(np.load(f"data/native-probes/probe_{frame}/sweep.npz"))
        for sim in (base, reuse):
            w = sim.worlds[0]
            w.args[2].copy_(device(a["reference"]))
            for key in ("old_q", "reference", "inertia"):
                start = w.header[FLOAT[key]]
                w.args[1][start : start + w.n * 3].copy_(device(a[key].ravel()))
            sim.runtime_batches[0].refresh(predict=True)
        count = compare(base.worlds[0], reuse.worlds[0])
        # Same reference and small displacements must reuse, with exact geometry.
        for sign in (1, -1):
            for sim in (base, reuse):
                sim.worlds[0].args[2][:, 0].add_(sign * 0.0001)
                sim.runtime_batches[0].refresh()
            compare(base.worlds[0], reuse.worlds[0])
            assert int(reuse.runtime_batches[0].search_cache.control[0, 0]) == 0
        rng = np.random.default_rng(frame)
        for _ in range(5):
            q = a["reference"] + rng.uniform(
                -0.0009, 0.0009, a["reference"].shape
            ).astype(np.float32)
            for sim in (base, reuse):
                sim.worlds[0].args[2].copy_(device(q))
                sim.runtime_batches[0].refresh()
            compare(base.worlds[0], reuse.worlds[0])
            assert int(reuse.runtime_batches[0].search_cache.control[0, 0]) == 0
        cache = reuse.runtime_batches[0].search_cache
        result.append(
            dict(
                frame=frame,
                dat=count,
                cache=cache.control.cpu().tolist(),
                bytes=cache.bytes,
            )
        )
    return result


def heterogeneous():
    models = [cloth(5) for _ in range(3)]
    for j, m in enumerate(models):
        if j % 2:
            for key in ("tri_indices", "tri_poses", "tri_materials", "tri_areas"):
                m.data[key] = m.data[key][::-1].copy()
        m.contact.capacity = 4096
    base, reuse = (
        Simulation(models, search_reuse=False, local_dat=False),
        Simulation(models, search_reuse=True),
    )
    rng = np.random.default_rng(812)
    initial = [
        m.rest + rng.normal(0, 0.09, m.rest.shape).astype(np.float32) for m in models
    ]
    checks = []
    for iteration in range(5):
        for wi, q0 in enumerate(initial):
            q = q0.copy()
            q[wi, 0] += [0, 0.0004, 0.004, 0.0042, 0.01][iteration] * (wi == 1)
            for sim in (base, reuse):
                w = sim.worlds[wi]
                w.args[2].copy_(device(q))
                start = w.header[FLOAT["inertia"]]
                w.args[1][start : start + w.n * 3].copy_(device((q + 0.001).ravel()))
        for sim in (base, reuse):
            sim.runtime_batches[0].refresh(first=iteration == 0, predict=iteration == 0)
        checks.append([compare(a, b) for a, b in zip(base.worlds, reuse.worlds)])
        flags = reuse.runtime_batches[0].search_cache.control[:, 0].cpu().tolist()
        assert flags == (
            [1, 1, 1]
            if iteration == 0
            else [0, 1, 0]
            if iteration in (2, 4)
            else [0, 0, 0]
        ), flags
        for sim in (base, reuse):
            sim.runtime_batches[0].snapshot_history()
    # Changing a predicate invalidates only the changed world's cache.
    for sim in (base, reuse):
        sim.worlds[2].settings[1] *= 2
        sim.runtime_batches[0].refresh()
    assert reuse.runtime_batches[0].search_cache.control[:, 0].cpu().tolist() == [
        0,
        0,
        1,
    ]
    for a, b in zip(base.worlds, reuse.worlds):
        compare(a, b)
    # Capacity failure is sticky, never accepted as a truncated successful cache.
    small = Simulation([models[0]], search_reuse=True, cache_capacity=1)
    small.worlds[0].args[2].copy_(device(initial[0]))
    small.runtime_batches[0].refresh(predict=True)
    assert int(small.worlds[0].count[2]) & 1
    return checks


def birth_removal():
    from vertex_lab.model import ContactSettings

    m = Model.mesh(
        [
            [0, 0, 0],
            [0.1, 0, 0],
            [0, 0.1, 0],
            [0, 0, 0.0104],
            [0.1, 0, 0.0104],
            [0, 0.1, 0.0104],
        ],
        triangles=[[0, 1, 2], [3, 4, 5]],
        contact=ContactSettings(capacity=128, swept_prediction=False),
    )
    base, reuse = (
        Simulation([m], search_reuse=False, local_dat=False),
        Simulation([m], search_reuse=True),
    )
    counts = []
    for height in (0.0104, 0.0096, 0.0104):
        for sim in (base, reuse):
            sim.worlds[0].args[2][3:, 2] = height
            sim.runtime_batches[0].refresh()
        counts.append(compare(base.worlds[0], reuse.worlds[0]))
    assert counts[0] == counts[2] == 0 and counts[1] > 0, counts
    assert int(reuse.runtime_batches[0].search_cache.control[0, 3]) == 1
    # An unusable optional culling direction disables pruning, not the pair.
    reuse.runtime_batches[0].search_cache.axes.fill_(float("nan"))
    for sim in (base, reuse):
        sim.worlds[0].args[2][3:, 2] = 0.0096
        sim.runtime_batches[0].refresh()
    assert compare(base.worlds[0], reuse.worlds[0]) > 0
    return counts


def dat():
    result = []
    for frame in (56, 110, 156):
        w = Work(Path(f"data/native-probes/probe_{frame}/sweep.npz"))
        args = [a.unsqueeze(0).clone() for a in w.args]
        base = [a.clone() for a in args]
        ni, nf, cap = args[0].shape[1], args[1].shape[1], args[5].shape[1]
        stages = {
            name: make_world_stage(
                1, w.n, ni, nf, cap, len(w.a["dat_candidates"]), name
            )
            for name in ("local", "dat", "apply")
        }
        cached = LocalDAT(1, w.n, ni, nf, len(w.a["dat_candidates"]))
        for c in range(w.nc):
            for data, fn in ((base, stages["dat"]), (args, cached)):
                stages["local"](*data, c)
                fn(*data, c)
                stages["apply"](*data, c)
            for index in (2, 3, 4):
                torch.testing.assert_close(args[index], base[index], rtol=0, atol=0)
        result.append(dict(frame=frame, colors=w.nc, exact=True, bytes=cached.bytes))
    return result


def mixed_anchor_lifetimes():
    m = cloth(5, ground=False)
    m.contact.capacity = 4096
    base = Simulation([m], search_reuse=False, local_dat=False)
    reuse = Simulation([m])
    cache = reuse.runtime_batches[0].search_cache
    rng = np.random.default_rng(702)
    q = m.rest * 0.05
    q[:, 2] += rng.uniform(-0.001, 0.001, len(q)).astype(np.float32)
    for sim in (base, reuse):
        sim.worlds[0].args[2].copy_(device(q))
        sim.runtime_batches[0].refresh()
    compare(base.worlds[0], reuse.worlds[0])
    dirty_nodes = []
    for iteration in range(30):
        # Every unchanged anchor can drift to the opposite side of its envelope.
        q = cache.anchor[0].cpu().numpy() + rng.uniform(
            -0.00095, 0.00095, q.shape
        ).astype(np.float32)
        q[iteration % len(q), iteration % 3] += 0.003 * (-1 if iteration % 2 else 1)
        for sim in (base, reuse):
            sim.worlds[0].args[2].copy_(device(q))
            sim.runtime_batches[0].refresh()
        compare(base.worlds[0], reuse.worlds[0])
        assert int(cache.vertex_dirty.sum()) == 1
        marked = int(cache.node_dirty.sum())
        assert 0 < marked < cache.node_dirty.numel()
        dirty_nodes.append(marked)
        count = int(cache.control[0, 1])
        bank = int(cache.control[0, 3]) % 2
        pairs = cache.pairs[0, bank, :count].cpu().numpy()
        assert len(np.unique(pairs, axis=0)) == len(pairs)
    return dict(
        iterations=30,
        dirty_vertices_per_update=1,
        marked_nodes_min=min(dirty_nodes),
        marked_nodes_max=max(dirty_nodes),
        total_nodes=cache.node_dirty.numel(),
        exact_geometry=True,
        no_duplicate_pairs=True,
    )


def dat_branches():
    w = Work(Path("data/native-probes/probe_110/sweep.npz"))
    args = [a.unsqueeze(0).clone() for a in w.args]
    ni, nf, cap = args[0].shape[1], args[1].shape[1], args[5].shape[1]
    cached = LocalDAT(1, w.n, ni, nf, cap)
    plain = make_world_stage(1, w.n, ni, nf, cap, cap, "dat")
    ip = args[0][0]
    ip[2] = 1
    offset = int(ip[INT["dat_candidates"]])
    reference = int(ip[FLOAT["reference"]])
    cases = [
        (0, [[0.2, 0.2, 0.01], [0, 0, 0], [1, 0, 0], [0, 1, 0]]),
        (0, [[0.2, 0.2, 0], [0, 0, 0], [1, 0, 0], [0, 1, 0]]),
        (1, [[0, 0, 0], [1, 0, 0], [0, 0.01, 0], [1, 0.01, 0]]),
        (1, [[0, 0, 0], [1, 0, 0], [0.5, -0.5, 0], [0.5, 0.5, 0]]),
        (1, [[0, 0, 0], [0, 0, 0], [0, 0, 0], [0, 0, 0]]),
        (1, [[0, 0, 0], [1e-4, 0, 0], [0, 0, 0.001], [1e-4, 0, 0.001]]),
    ]
    rng = np.random.default_rng(82)
    for kind, positions in cases:
        ip[offset : offset + 5].copy_(device([kind, 0, 1, 2, 3], dtype=torch.int32))
        args[1][0, reference : reference + 12].copy_(
            device(np.asarray(positions, np.float32).ravel())
        )
        for color in range(4):
            args[3][0, :4].copy_(device(rng.normal(0, 0.2, (4, 3)).astype(np.float32)))
            args[4].fill_(1)
            plain(*args, color)
            expected = args[4].clone()
            args[4].fill_(1)
            cached(*args, color)
            torch.testing.assert_close(args[4], expected, rtol=0, atol=0)
    return dict(cases=len(cases), colors_each=4, exact=True)


if __name__ == "__main__":
    result = dict(
        native=native(),
        heterogeneous=heterogeneous(),
        birth_removal=birth_removal(),
        local_dat=dat(),
        dat_branches=dat_branches(),
        mixed_anchor_lifetimes=mixed_anchor_lifetimes(),
    )
    Path("results/collision-reuse-check.json").write_text(
        json.dumps(result, indent=2) + "\n"
    )
    print(json.dumps(result, indent=2))
