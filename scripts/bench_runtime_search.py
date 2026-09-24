# ruff: noqa: E741
"""Matched frozen-state search costs; separate from complete dynamic throughput."""

import argparse
import json
from pathlib import Path
import sys
import time
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from vertex_lab.model import Model
from vertex_lab.runtime import World, device
from vertex_lab.tile_runtime import make_detect, make_contacts
from vertex_lab.packing import FLOAT


def measure(fn, repeats):
    fn()
    torch.cuda.synchronize()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        fn()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        fn()
    times = []
    for _ in range(repeats):
        start, end = (
            torch.cuda.Event(enable_timing=True),
            torch.cuda.Event(enable_timing=True),
        )
        start.record()
        graph.replay()
        end.record()
        end.synchronize()
        times.append(start.elapsed_time(end))
    return dict(
        gpu_ms_p50=float(np.median(times)), gpu_ms_p95=float(np.percentile(times, 95))
    )


def run(args):
    model = Model.load(args.scene / "model.npz")
    with np.load(args.probe) as a:
        snapshot = {k: a[k].copy() for k in a.files}
    begin = time.perf_counter()
    w = World(model, positions=snapshot["reference"])
    torch.cuda.synchronize()
    build = time.perf_counter() - begin
    for key in ("old_q", "inertia"):
        start = w.header[FLOAT[key]]
        w.args[1][start : start + 3 * w.n].copy_(device(snapshot[key].ravel()))
    w.refresh()
    w.snapshot_history()
    I, F, Q = w.args[:3]
    detectors = [
        make_detect(
            w.n,
            len(model.data["tri_indices"]),
            len(model.data["edge_indices"]),
            len(model.planes),
            w.ni,
            w.nf,
            w.cap,
            k,
        )
        for k in range(3)
    ]
    linear = make_contacts(w.n, w.ni, w.nf, w.cap, "history", hashed=False)

    def exhaustive():
        w.count[:2].zero_()
        for fn in detectors:
            fn(I, F, Q, w.rest, w.planes, w.count, w.keys, w.settings, 0)

    def refit():
        for nodes, bounds, refits, query in w.trees:
            for fn, ids in refits:
                fn(I, F, Q, nodes, ids, bounds, 0)

    def query():
        w.count[:2].zero_()
        for nodes, bounds, refits, fn in w.trees:
            fn(I, F, Q, w.rest, w.count, w.keys, w.settings, nodes, bounds, 0)
        w.plane_detector(I, F, Q, w.rest, w.planes, w.count, w.keys, w.settings, 0)

    def indexed():
        refit()
        query()

    cargs = (
        I,
        F,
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
        0,
        w.history_table,
    )
    result = dict(
        vertices=w.n,
        edges=len(model.data["edge_indices"]),
        triangles=len(model.data["tri_indices"]),
        world_setup_seconds=build,
        spatial_bytes=sum(
            t.numel() * t.element_size()
            for nodes, bounds, levels, _ in w.trees
            for t in [nodes, bounds] + [ids for _, ids in levels]
        ),
        hash_bytes=w.history_table.numel() * 4,
        refit_dispatches=sum(len(t[2]) for t in w.trees),
        query_dispatches=len(w.trees) + int(bool(len(model.planes))),
        exhaustive_pairs=w.n * len(model.data["tri_indices"])
        + len(model.data["edge_indices"]) ** 2,
    )
    result["refit"] = measure(refit, args.repeats)
    result["query"] = measure(query, args.repeats)
    result["refit_query"] = measure(indexed, args.repeats)
    result["exhaustive"] = measure(exhaustive, min(args.repeats, 7))
    w.refresh()
    w.snapshot_history()
    result["contacts"] = int(w.count[1])
    result["candidates"] = int(w.count[0])
    result["history_linear"] = measure(lambda: linear(*cargs), args.repeats)
    result["history_hash_lookup"] = measure(
        lambda: w.contact_kernels["history"](*cargs), args.repeats
    )
    result["history_snapshot_index"] = measure(w.snapshot_history, args.repeats)
    result["scope"] = (
        "Same prepared real state; search and history timings include recorded device dispatches, exclude build/compilation and host completion. Not complete physics."
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(__doc__)
    p.add_argument("--scene", type=Path, default=Path("data/original-grasp-v3"))
    p.add_argument(
        "--probe", type=Path, default=Path("data/native-probes/probe_110/sweep.npz")
    )
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--repeats", type=int, default=51)
    run(p.parse_args())
