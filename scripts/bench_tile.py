"""Validate and time inferred tile layouts on restored real prepared states."""

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from vertex_lab.tile_local import make_local
from throughput import Work, compile_set, CONFIGS, graph, measure_graphs

TILES = {
    "v8a8t64": (8, 8, 64),
    "v8a16t128": (8, 16, 128),
    "v16a8t128": (16, 8, 128),
    "v32a8t256": (32, 8, 256),
    "v32a4t128": (32, 4, 128),
    "v16a4t128": (16, 4, 128),
}


def validate_input(w):
    # Packing constructs CSR from these arrays. Kernel guards mask partial tiles;
    # these host checks establish validity of indirect reads, outside timing.
    for key in ("tri_indices", "tet_indices"):
        assert np.all((w.a[key] >= 0) & (w.a[key] < w.n))
    edges = w.a["edge_indices"]
    assert np.all((edges >= -1) & (edges < w.n))
    used = (edges[:, 0] >= 0) & (edges[:, 1] >= 0)
    assert np.all(edges[used] >= 0)
    contacts = w.a["contact_ids"]
    assert np.all((contacts >= -1) & (contacts < w.n))
    assert np.all((w.a["particle_colors"] >= 0) & (w.a["particle_colors"] < w.nc))


def run(a):
    a.output.mkdir(parents=True, exist_ok=False)
    works = [Work(p) for p in a.inputs]
    for w in works:
        validate_input(w)
    assert len({w.n for w in works}) == 1
    cap = max(int(np.bincount(w.a["particle_colors"]).max()) for w in works)
    ks = compile_set(works[0].n, CONFIGS["striped320"], ["split", "fused"])
    for m, k in ks.items():
        (a.output / f"baseline-{m}.cu").write_text(k.get_kernel_source())
    tiles, compile_s = {}, {}
    for name in a.tiles:
        start = time.perf_counter()
        tiles[name] = make_local(works[0].n, *TILES[name], color_capacity=cap)
        compile_s[name] = time.perf_counter() - start
        (a.output / f"{name}.cu").write_text(tiles[name].get_kernel_source())
    scratch = [torch.zeros((w.n, 12), device="cuda") for w in works]

    def local(wi, name, color):
        w = works[wi]
        if name in tiles:
            tiles[name](*w.args, scratch[wi], color)
        else:
            ks[0](*w.args, color)

    def sweep(wi, name):
        w = works[wi]
        if name == "cuda-fused":
            ks[4](*w.args, 0)
        else:
            for c in range(w.nc):
                local(wi, name, c)
                ks[1](*w.args, c)
                ks[2](*w.args, c)
            ks[3](*w.args, 0)

    checks = []
    names = ["cuda-split", "cuda-fused", *a.tiles]
    for wi, w in enumerate(works):
        for name in names:
            local_max = 0.0
            if name != "cuda-fused":
                for c in range(w.nc):
                    w.reset()
                    w.args[2].copy_(torch.as_tensor(w.a["trace_q"][c], device="cuda"))
                    if c:
                        w.args[3].copy_(
                            torch.as_tensor(w.a["trace_dout"][c - 1], device="cuda")
                        )
                    local(wi, name, c)
                    d = w.args[3].cpu().numpy()
                    local_max = max(
                        local_max, float(abs(d - w.a["trace_dstar"][c]).max())
                    )
                    np.testing.assert_allclose(
                        d, w.a["trace_dstar"][c], atol=1e-7, rtol=0
                    )
            w.reset()
            sweep(wi, name)
            actual = w.output()
            targets = [
                w.a["trace_qout"][-1],
                w.a["trace_dout"][-1],
                w.a["trace_t"][-1],
                w.a["dual_lam"],
                w.a["dual_k"],
            ]
            errors = {}
            for label, got, ref, tol in zip(
                ["q_m", "d_m", "t", "lambda_N", "k_N_per_m"],
                actual,
                targets,
                [1e-7, 1e-7, 5e-6, 1e-5, 1e-4],
            ):
                errors[label] = float(abs(got - ref).max(initial=0))
                np.testing.assert_allclose(got, ref, atol=tol, rtol=0)
            np.testing.assert_array_equal(actual[2] < 1, targets[2] < 1)
            checks.append(
                dict(input=str(a.inputs[wi]), name=name, local_m=local_max, **errors)
            )
            print(checks[-1], flush=True)
    (a.output / "checks.json").write_text(json.dumps(checks, indent=2))

    # Single-sweep GPU/host completion latency: restore outside measured interval.
    gs, resetters = {}, {}
    for wi, w in enumerate(works):
        for name in names:
            key = f"{wi}/{name}"
            w.reset()
            gs[key] = graph(lambda wi=wi, name=name: sweep(wi, name))
            resetters[key] = w.reset
    single = measure_graphs(gs, a.samples, resetters)

    # Local color 3 at native entry; only the local solve/reset kernel is timed.
    lg, lr = {}, {}
    for wi, w in enumerate(works):
        q = torch.as_tensor(w.a["trace_q"][3], device="cuda")
        d = torch.as_tensor(w.a["trace_dout"][2], device="cuda")

        def reset(w=w, q=q, d=d):
            w.reset()
            w.args[2].copy_(q)
            w.args[3].copy_(d)

        for name in ["cuda-split", *a.tiles]:
            key = f"{wi}/{name}"
            reset()
            lg[key] = graph(lambda wi=wi, name=name: local(wi, name, 3))
            lr[key] = reset
    local_rows = measure_graphs(lg, a.samples, lr)

    # Prepared throughput includes device restores for every work item.
    bg = {}
    for name in names:

        def batch(name=name):
            for _ in range(a.batch_rounds):
                for wi, w in enumerate(works):
                    w.reset()
                    sweep(wi, name)

        bg[name] = graph(batch)
    batch_rows = measure_graphs(bg, a.samples)
    count = len(works) * a.batch_rounds

    def summarize(rows, divisor=1):
        result = {}
        for name in sorted({r["name"] for r in rows}):
            result[name] = {
                field: dict(
                    zip(
                        ["p50", "p95", "p99"],
                        np.percentile(
                            [r[field] / divisor for r in rows if r["name"] == name],
                            [50, 95, 99],
                        ).tolist(),
                    )
                )
                for field in ["gpu_us", "host_us"]
            }
        return result

    sources = {
        str(p): hashlib.sha256(p.read_bytes()).hexdigest()
        for folder in ["src", "scripts"]
        for p in Path(folder).rglob("*")
        if p.suffix in (".py", ".cuh")
    }
    result = dict(
        configs={n: TILES[n] for n in a.tiles},
        color_capacity=cap,
        compile_s=compile_s,
        samples=a.samples,
        batch_count=count,
        single=summarize(single),
        local_color3=summarize(local_rows),
        amortized=summarize(batch_rows, count),
        sources=sources,
        checks=checks,
    )
    (a.output / "raw.json").write_text(
        json.dumps(dict(single=single, local=local_rows, batch=batch_rows))
    )
    (a.output / "summary.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result["amortized"], indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(__doc__)
    p.add_argument("inputs", nargs="+", type=Path)
    p.add_argument("--tiles", nargs="+", choices=TILES, default=list(TILES))
    p.add_argument("--samples", type=int, default=201)
    p.add_argument("--batch-rounds", type=int, default=32)
    p.add_argument("--output", type=Path, required=True)
    run(p.parse_args())
