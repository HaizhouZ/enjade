"""Independent-world query layout correctness and warmed standalone query costs."""

import argparse
import json
from pathlib import Path
import sys
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from vertex_lab.model import Model, cloth
from vertex_lab.runtime import Simulation, device
from vertex_lab.tile_spatial import make_query
from vertex_lab.packing import INT, FLOAT


def rows(w):
    nd, nc, status = map(int, w.count.cpu().tolist())
    assert status == 0

    def field(key, width):
        index = int(w.header[INT[key] if key in INT else FLOAT[key]])
        src = w.args[0] if key in INT else w.args[1]
        return src[index : index + nc * width].cpu().numpy().reshape(nc, width)

    index = int(w.header[INT["dat_candidates"]])
    dat = sorted(
        map(tuple, w.args[0][index : index + nd * 5].cpu().numpy().reshape(nd, 5))
    )
    keys = list(map(tuple, w.keys[:nc].cpu().numpy()))
    order = sorted(range(nc), key=lambda j: keys[j])
    return (
        dat,
        sorted(keys),
        [
            field(k, width)[order]
            for k, width in [
                ("contact_ids", 4),
                ("contact_weights", 4),
                ("contact_normals", 3),
            ]
        ],
    )


def measure(fn, args, count, repeats=31):
    for _ in range(3):
        count.zero_()
        fn(*args)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    count.zero_()
    with torch.cuda.graph(graph):
        fn(*args)
    values = []
    for _ in range(repeats):
        count.zero_()
        a, b = (
            torch.cuda.Event(enable_timing=True),
            torch.cuda.Event(enable_timing=True),
        )
        a.record()
        graph.replay()
        b.record()
        b.synchronize()
        values.append(a.elapsed_time(b) * 1000)
    return dict(
        zip(
            ("p50_us", "p95_us", "p99_us"),
            map(float, np.percentile(values, [50, 95, 99])),
        )
    )


def select_query_layout(sim, interleave=True):
    """Explicit benchmark override, reapplied after constructing/replacing groups."""
    for batch in sim.runtime_batches:
        w = batch.worlds[0]
        for index, (kind, nn, _) in enumerate(w.tree_specs):
            nodes, bounds, refits, _ = batch.trees[index]
            fn = make_query(
                w.n,
                len(w.model.data["edge_indices"]),
                w.ni,
                w.nf,
                nn,
                w.cap,
                kind,
                worlds=batch.size,
                interleave=interleave,
            )
            batch.trees[index] = (nodes, bounds, refits, fn)


def check(sim):
    result = []
    for batch in sim.runtime_batches:
        batch.refresh(first=True)
        w = batch.worlds[0]
        i, f, q, *_ = batch.args
        for index, (kind, nn, lengths) in enumerate(w.tree_specs):
            nodes, bounds, refits, base = batch.trees[index]
            tiled = make_query(
                w.n,
                len(w.model.data["edge_indices"]),
                w.ni,
                w.nf,
                nn,
                w.cap,
                kind,
                worlds=batch.size,
                interleave=True,
            )
            args = (
                i,
                f,
                q,
                batch.rest,
                batch.count,
                batch.keys,
                batch.settings,
                nodes,
                bounds,
                0,
            )
            batch.count.zero_()
            base(*args)
            expected = [rows(world) for world in batch.worlds]
            batch.count.zero_()
            tiled(*args)
            actual = [rows(world) for world in batch.worlds]
            for a, b in zip(actual, expected):
                assert a[:2] == b[:2]
                for x, y in zip(a[2], b[2]):
                    np.testing.assert_array_equal(x, y)
            result.append(
                dict(
                    worlds=batch.size,
                    kind=kind,
                    ordinary=measure(base, args, batch.count),
                    interleaved=measure(tiled, args, batch.count),
                    exact_geometry=True,
                    dat_counts=[len(r[0]) for r in expected],
                )
            )
    return result


def run(native):
    if native:
        model = Model.load("data/original-grasp-v3/model.npz")
        sim = Simulation([model.clone() for _ in range(8)], sweeps=1)
        a = dict(np.load("data/native-probes/probe_110/sweep.npz"))
        for w in sim.worlds:
            w.args[2].copy_(device(a["reference"]))
            for key in ("old_q", "reference", "inertia"):
                start = w.header[FLOAT[key]]
                w.args[1][start : start + 3 * w.n].copy_(device(a[key].ravel()))
    else:
        model = cloth(5)
        model.contact.capacity = 4096
        models = [model.clone() for _ in range(8)]
        for wi, m in enumerate(models):
            if wi % 2:
                for key in ("tri_indices", "tri_poses", "tri_materials", "tri_areas"):
                    m.data[key] = m.data[key][::-1].copy()
                m.rest[:, 0] *= -1
        sim = Simulation(models, sweeps=1)
        rng = np.random.default_rng(918)
        for wi, w in enumerate(sim.worlds):
            q = w.model.rest.copy()
            q[:, :2] *= 0.09 if wi % 2 else 1
            q += rng.normal(0, 0.003, q.shape).astype(np.float32)
            w.args[2].copy_(device(q))
            for key in ("old_q", "reference", "inertia"):
                start = w.header[FLOAT[key]]
                w.args[1][start : start + 3 * w.n].copy_(device(q.ravel()))
    return check(sim)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--native", action="store_true")
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    result = run(a.native)
    a.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
