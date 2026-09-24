"""Ablate cross-color residency with matched ownership, laws and barriers."""

import argparse
import hashlib
import json
import re
import sys
import time
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from vertex_lab.resident import make_resident, make_visibility
from vertex_lab.resident_packing import spatial_order, balanced_order, prepare, traffic
from vertex_lab.kernels import SOURCE
from throughput import Work, compile_set, CONFIGS, graph, measure_graphs

PLANS = {
    "spatial24": (24, 40, 320, False),
    "balanced24": (24, 40, 320, True),
    "balanced48": (48, 16, 128, True),
}


def validate(w, fn, extra, trace=False):
    w.reset()
    fn(*w.args, *extra)
    out = w.output()
    a = w.a
    checks = {}
    for name, x, y, tol in [
        ("q", out[0], a["trace_qout"][-1], 1e-7),
        ("d", out[1], a["trace_dout"][-1], 1e-7),
        ("t", out[2], a["trace_t"][-1], 5e-6),
        ("lam", out[3], a["dual_lam"], 1e-5),
        ("k", out[4], a["dual_k"], 1e-4),
    ]:
        checks[name] = float(abs(x - y).max(initial=0))
        np.testing.assert_allclose(x, y, atol=tol, rtol=0)
    np.testing.assert_array_equal(out[2] < 1, a["trace_t"][-1] < 1)
    if trace:
        tr = extra[-1].cpu().numpy()
        for name, x, y, tol in [
            ("dstar", tr[:, :, :3], a["trace_dstar"], 1e-7),
            ("q_colors", tr[:, :, 3:6], a["trace_qout"], 1e-7),
            ("t_colors", tr[:, :, 6], a["trace_t"], 5e-6),
            ("d_colors", tr[:, :, 7:10], a["trace_dout"], 1e-7),
        ]:
            checks[name] = float(abs(x - y).max(initial=0))
            np.testing.assert_allclose(x, y, atol=tol, rtol=0)
        np.testing.assert_array_equal(tr[:, :, 6] < 1, a["trace_t"] < 1)
    return checks


def run(a):
    a.output.mkdir(parents=True, exist_ok=False)
    arrays = [dict(np.load(p)) for p in a.inputs]
    n = len(arrays[0]["reference"])
    baseline = compile_set(n, CONFIGS["striped320"], ["fused"])
    runs = {}
    works_by_name = {}
    refreshes = {}
    checks = []
    prep = {}
    kernels = {}
    originals = [Work(p) for p in a.inputs]
    runs["original"] = [w.runner(baseline, "fused") for w in originals]
    works_by_name["original"] = originals
    for plan in a.plans:
        blocks, vertices, threads, balanced = PLANS[plan]
        started = time.perf_counter()
        permutation = (
            balanced_order(arrays[0]["reference"], arrays[0]["particle_colors"], blocks)
            if balanced
            else spatial_order(arrays[0]["reference"], blocks)
        )
        part_s = time.perf_counter() - started
        works = []
        extras = []
        updates = []
        info = []
        vis = [make_visibility(n, blocks, i) for i in [0, 1]]
        for wi, arr in enumerate(arrays):
            started = time.perf_counter()
            packed, jobs, counts, static, expected = prepare(arr, permutation, blocks)
            pack_s = time.perf_counter() - started
            path = a.output / f"{plan}-{wi}.npz"
            np.savez(path, **packed)
            w = Work(path)

            def to(x):
                return torch.as_tensor(x, device="cuda")

            mask = torch.full((n, 2), 7, dtype=torch.int32, device="cuda")
            st = to(static)

            def update(w=w, st=st, mask=mask, vis=vis):
                vis[0](w.args[0], st, mask)
                vis[1](w.args[0], st, mask)

            update()
            np.testing.assert_array_equal(mask.cpu().numpy(), expected)
            # Empty -> full refresh tests stale boundary/endpoint removal.
            header = w.args[0][:4].clone()
            w.args[0][2:4] = 0
            update()
            np.testing.assert_array_equal(
                mask.cpu().numpy(), np.stack([static, np.zeros(n, np.int32)], axis=1)
            )
            w.args[0][:4].copy_(header)
            update()
            np.testing.assert_array_equal(mask.cpu().numpy(), expected)
            works.append(w)
            extras.append(
                [to(jobs), to(counts), mask, torch.zeros((8, n, 10), device="cuda")]
            )
            updates.append(update)
            info.append(
                dict(
                    input=str(a.inputs[wi]),
                    representation_prep_s=pack_s,
                    max_color_count=int(counts.max()),
                    **traffic(packed, (n + blocks - 1) // blocks, expected),
                )
            )
        prep[plan] = dict(
            partition_s=part_s,
            frames=info,
            permutation_sha256=hashlib.sha256(permutation.tobytes()).hexdigest(),
        )
        runs[plan + "/cuda"] = [w.runner(baseline, "fused") for w in works]
        works_by_name[plan + "/cuda"] = works
        refreshes[plan] = updates
        if a.trace:
            tr = make_resident(
                n,
                blocks,
                jobs.shape[2],
                SOURCE,
                vertices=vertices,
                threads=threads,
                trace=True,
            )
            for wi, (w, ex) in enumerate(zip(works, extras)):
                result = validate(w, tr, ex, True)
                checks.append(dict(name=plan + "/trace", frame=wi, errors=result))
                print("TRACE", plan, wi, result, flush=True)
        uncached_outputs = []
        for variant in ["uncached", "full", "sparse"]:
            name = plan + "/" + variant
            start = time.perf_counter()
            fn = make_resident(
                n,
                blocks,
                jobs.shape[2],
                SOURCE,
                vertices=vertices,
                threads=threads,
                resident=variant != "uncached",
                sparse=variant == "sparse",
            )
            compile_s = time.perf_counter() - start
            source = fn.get_kernel_source()
            (a.output / (name.replace("/", "-") + ".cu")).write_text(source)
            shared = 0
            if "extern __shared__" in source:
                # Cached kernels can omit device IR. Read the actual last CUDA
                # launch argument from the persisted host wrapper instead.
                host = fn.get_host_source()
                (a.output / (name.replace("/", "-") + ".host.cu")).write_text(host)
                count = int(
                    re.search(
                        r"TVMFFIFunctionCall\(main_kernel_packed,.*?stack_ffi_any, (\d+),",
                        host,
                    ).group(1)
                )
                shared = int(
                    re.search(
                        r"\["
                        + str(count - 1)
                        + r"\]\.v_int64\) = \(\(int64_t\)(\d+)\);",
                        host,
                    ).group(1)
                )
            kernels[name] = dict(
                blocks=blocks,
                threads=threads,
                dynamic_shared_bytes=shared,
                compile_s=compile_s,
            )
            fns = []
            for wi, (w, ex) in enumerate(zip(works, extras)):
                result = validate(w, fn, ex)
                if variant == "uncached":
                    uncached_outputs.append(w.output())
                else:
                    result["matched_uncached_max"] = [
                        float(abs(x - y).max(initial=0))
                        for x, y in zip(w.output(), uncached_outputs[wi])
                    ]
                checks.append(dict(name=name, frame=wi, errors=result))
                print("VERIFIED", name, wi, result, flush=True)
                fns.append(lambda w=w, ex=ex, fn=fn: fn(*w.args, *ex))
            runs[name] = fns
            works_by_name[name] = works
        # Cost of dynamic metadata is charged only to the path which uses it.
        runs[plan + "/sparse+refresh"] = [
            lambda u=u, f=f: (u(), f()) for u, f in zip(updates, runs[plan + "/sparse"])
        ]
        works_by_name[plan + "/sparse+refresh"] = works
    for name, fs in runs.items():
        if name == "original" or name.endswith("/cuda"):
            for wi, (w, fn) in enumerate(zip(works_by_name[name], fs)):
                result = validate(w, lambda *unused, fn=fn: fn(), [])
                checks.append(dict(name=name, frame=wi, errors=result))
    (a.output / "checks.json").write_text(json.dumps(checks, indent=2))
    (a.output / "kernels.json").write_text(json.dumps(kernels, indent=2))
    # One sweep, reset outside timing; capture and warmup also outside timing.
    sg = {}
    sr = {}
    for name, fs in runs.items():
        for wi, (w, fn) in enumerate(zip(works_by_name[name], fs)):
            w.reset()
            key = f"{name}@{wi}"
            sg[key] = graph(fn)
            sr[key] = w.reset
    single = measure_graphs(sg, a.samples, sr)
    bg = {}
    for name, fs in runs.items():
        ws = works_by_name[name]

        def batch(ws=ws, fs=fs):
            for _ in range(a.batch_rounds):
                for w, fn in zip(ws, fs):
                    w.reset()
                    fn()

        bg[name] = graph(batch)
    batches = measure_graphs(bg, a.samples)
    mg = {
        f"{p}@{wi}": graph(fn)
        for p, fs in refreshes.items()
        for wi, fn in enumerate(fs)
    }
    metadata = measure_graphs(mg, a.samples)

    def stats(rows, divisor=1):
        return {
            key: {
                field: {
                    f"p{p}": float(
                        np.percentile(
                            [r[field] / divisor for r in rows if r["name"] == key], p
                        )
                    )
                    for p in [50, 95, 99]
                }
                for field in ["gpu_us", "host_us"]
            }
            for key in sorted({r["name"] for r in rows})
        }

    result = dict(
        plans={p: PLANS[p] for p in a.plans},
        samples=a.samples,
        batch_items=a.batch_rounds * len(arrays),
        single=stats(single),
        amortized=stats(batches, a.batch_rounds * len(arrays)),
        metadata=stats(metadata),
        preparation=prep,
        kernels=kernels,
        checks=checks,
        source_hashes={
            str(p): hashlib.sha256(p.read_bytes()).hexdigest()
            for folder in ["src", "scripts"]
            for p in Path(folder).rglob("*")
            if p.suffix in [".py", ".cuh"]
        },
    )
    (a.output / "raw.json").write_text(
        json.dumps(dict(single=single, batch=batches, metadata=metadata))
    )
    (a.output / "summary.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result["amortized"], indent=2), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(__doc__)
    p.add_argument("inputs", nargs="+", type=Path)
    p.add_argument("--plans", nargs="+", choices=PLANS, default=["balanced24"])
    p.add_argument("--trace", action="store_true")
    p.add_argument("--samples", type=int, default=101)
    p.add_argument("--batch-rounds", type=int, default=16)
    p.add_argument("--output", type=Path, required=True)
    run(p.parse_args())
