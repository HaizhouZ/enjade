# ruff: noqa: E402
"""Matched striped tile stages, gathered positions and cross-color cache reuse."""

import argparse
import hashlib
import json
from pathlib import Path
import re
import sys
import time

import numpy as np
import torch

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / "src")]
from throughput import Work, compile_set, CONFIGS, graph, measure_graphs
from bench_tile import validate_input
from bench_resident import validate
from vertex_lab.kernels import SOURCE
from vertex_lab.tile_sweep import make_staged
from vertex_lab.tile_gather import prepare_gather, validate_gather


def statistics(rows, divisor=1):
    return {
        name: {
            field: {
                f"p{p}": float(
                    np.percentile(
                        [r[field] / divisor for r in rows if r["name"] == name], p
                    )
                )
                for p in (50, 95, 99)
            }
            for field in ("gpu_us", "host_us")
        }
        for name in sorted({r["name"] for r in rows})
    }


def shared_bytes(fn):
    if "extern __shared__" not in fn.get_kernel_source():
        return 0
    host = fn.get_host_source()
    count = int(
        re.search(
            r"TVMFFIFunctionCall\(main_kernel_packed,.*?stack_ffi_any, (\d+),", host
        ).group(1)
    )
    return int(
        re.search(
            r"\[" + str(count - 1) + r"\]\.v_int64\) = \(\(int64_t\)(\d+)\);", host
        ).group(1)
    )


def extra_for(w, plan, capacity):
    padded = np.zeros((24, capacity), np.int32)
    padded[:, : plan["gather"].shape[1]] = plan["gather"]

    def to(x):
        return torch.as_tensor(x, device="cuda")

    return [
        to(padded),
        to(plan["counts"]),
        to(plan["lookup"]),
        torch.zeros((8, w.n, 10), device="cuda"),
        torch.zeros((w.n, 12), device="cuda"),
        torch.full(
            (len(w.a["contact_lam"]) * 4, 4), -1, device="cuda", dtype=torch.int32
        ),
    ]


def run(a):
    a.output.mkdir(parents=True, exist_ok=False)
    works = [Work(path) for path in a.inputs]
    plans, prep = [], []
    for w in works:
        validate_input(w)
        assert w.nc == 8 and np.bincount(w.a["particle_colors"]).max() <= 24 * 40
        assert len(w.a["contact_ids"]) <= 24 * 320
        assert len(w.a["dat_candidates"]) <= 24 * 320
        start = time.perf_counter()
        plan = prepare_gather(w.a)
        elapsed = time.perf_counter() - start
        validate_gather(plan, w.a)
        # A plan must reject changed contact endpoints, including empty contacts.
        changed = dict(w.a, contact_ids=np.empty((0, 4), dtype=np.int32))
        try:
            validate_gather(plan, changed)
        except ValueError:
            pass
        else:
            raise AssertionError("Stale plan accepted")
        plans.append(plan)
        prep.append(
            dict(
                cpu_build_s=elapsed,
                capacity=plan["gather"].shape[1],
                min_read_count=int(plan["counts"].min()),
                total_read_count=int(plan["counts"].sum()),
                bytes=sum(plan[k].nbytes for k in ("gather", "counts", "lookup")),
                topology=plan["topology"],
            )
        )
    cap = max(p["gather"].shape[1] for p in plans)
    extras = []
    for w, p, info in zip(works, plans, prep):
        torch.cuda.synchronize()
        start = time.perf_counter()
        extra = extra_for(w, p, cap)
        torch.cuda.synchronize()
        info["device_upload_and_scratch_s"] = time.perf_counter() - start
        extras.append(extra)
    n = works[0].n
    baseline = compile_set(n, CONFIGS["striped320"], ["split", "fused"])
    runs = {"cuda": [w.runner(baseline, "fused") for w in works]}
    kernels = {}
    checks = []
    specs = {
        "inferred": ("direct", False),
        "direct": ("direct", True),
        "reload": ("reload", True),
        "retain": ("retain", True),
        "reload-map": ("reload", True),
        "retain-map": ("retain", True),
    }

    def save(name, fn, elapsed):
        (a.output / f"{name}.cu").write_text(fn.get_kernel_source())
        (a.output / f"{name}.host.cu").write_text(fn.get_host_source())
        kernels[name] = dict(
            blocks=24,
            threads=320,
            dynamic_shared_bytes=shared_bytes(fn),
            ptxas_register_usage_level=10,
            compile_s=elapsed,
        )

    for name in a.variants:
        mode, hinted = specs[name]
        start = time.perf_counter()
        fn = make_staged(
            n,
            SOURCE,
            mode=mode,
            capacity=cap if mode != "direct" else 1,
            hinted=hinted,
            shared_lookup=name.endswith("-map"),
        )
        save(name, fn, time.perf_counter() - start)
        fs = []
        for wi, (w, ex) in enumerate(zip(works, extras)):
            if mode == "direct":
                ex = [ex[0][:, :1].contiguous(), *ex[1:]]
            result = validate(
                w, lambda *unused, w=w, ex=ex, fn=fn: fn(*w.args, *ex, 0), []
            )
            checks.append(dict(name=name, frame=wi, errors=result))
            print("SWEEP", checks[-1], flush=True)
            fs.append(lambda w=w, ex=ex, fn=fn: fn(*w.args, *ex, 0))
        runs[name] = fs
        if a.trace:
            trace = make_staged(
                n,
                SOURCE,
                mode=mode,
                capacity=cap if mode != "direct" else 1,
                hinted=hinted,
                shared_lookup=name.endswith("-map"),
                trace=True,
            )
            for wi, (w, ex) in enumerate(zip(works, extras)):
                if mode == "direct":
                    ex = [ex[0][:, :1].contiguous(), *ex[1:]]
                # bench_resident.validate expects the trace as the last argument.
                result = validate(
                    w,
                    lambda *unused, w=w, ex=ex, trace=trace: trace(*w.args, *ex, 0),
                    [ex[3]],
                    True,
                )
                checks.append(dict(name=name + "/trace", frame=wi, errors=result))
                print("TRACE", checks[-1], flush=True)
    for wi, (w, fn) in enumerate(zip(works, runs["cuda"])):
        checks.append(
            dict(
                name="cuda",
                frame=wi,
                errors=validate(w, lambda *unused, fn=fn: fn(), []),
            )
        )
    # Direct local kernel: isolates staged math/layout from shared-cache overhead.
    start = time.perf_counter()
    local = make_staged(n, SOURCE, fused=False)
    save("local", local, time.perf_counter() - start)
    start = time.perf_counter()
    cached_local = make_staged(
        n, SOURCE, mode="retain", capacity=cap, fused=False, shared_lookup=True
    )
    save("local-cache", cached_local, time.perf_counter() - start)
    for wi, (w, ex) in enumerate(zip(works, extras)):
        ex = [ex[0][:, :1].contiguous(), *ex[1:]]
        for c in range(w.nc):
            w.reset()
            w.args[2].copy_(torch.as_tensor(w.a["trace_q"][c], device="cuda"))
            if c:
                w.args[3].copy_(
                    torch.as_tensor(w.a["trace_dout"][c - 1], device="cuda")
                )
            local(*w.args, *ex, c)
            out = w.args[3].cpu().numpy()
            np.testing.assert_allclose(out, w.a["trace_dstar"][c], atol=1e-7, rtol=0)
            checks.append(
                dict(
                    name="local",
                    frame=wi,
                    color=c,
                    max_d_m=float(abs(out - w.a["trace_dstar"][c]).max()),
                )
            )
    runs["cuda-split"] = [w.runner(baseline, "split") for w in works]
    split_fns = []
    for w, ex in zip(works, extras):
        ex = [ex[0][:, :1].contiguous(), *ex[1:]]

        def split(w=w, ex=ex):
            for c in range(w.nc):
                local(*w.args, *ex, c)
                baseline[1](*w.args, c)
                baseline[2](*w.args, c)
            baseline[3](*w.args, 0)

        split_fns.append(split)
        checks.append(
            dict(
                name="tile-split",
                errors=validate(w, lambda *unused, split=split: split(), []),
            )
        )
    runs["tile-split"] = split_fns
    (a.output / "checks.json").write_text(json.dumps(checks, indent=2))
    sg, resetters = {}, {}
    for name, fs in runs.items():
        for wi, (w, fn) in enumerate(zip(works, fs)):
            w.reset()
            key = f"{name}@{wi}"
            sg[key] = graph(fn)
            resetters[key] = w.reset
    single = measure_graphs(sg, a.samples, resetters)
    bg = {}
    for name, fs in runs.items():

        def batch(fs=fs):
            for _ in range(a.batch_rounds):
                for w, fn in zip(works, fs):
                    w.reset()
                    fn()

        bg[name] = graph(batch)
    batches = measure_graphs(bg, a.samples)
    lg, lr = {}, {}
    for wi, (w, ex) in enumerate(zip(works, extras)):
        cached_ex = ex
        ex = [ex[0][:, :1].contiguous(), *ex[1:]]
        q = torch.as_tensor(w.a["trace_q"][3], device="cuda")
        d = torch.as_tensor(w.a["trace_dout"][2], device="cuda")

        def reset(w=w, q=q, d=d):
            w.reset()
            w.args[2].copy_(q)
            w.args[3].copy_(d)

        for name in ("cuda", "tile", "tile-cache"):
            reset()
            key = f"{name}@{wi}"
            runner = (
                (lambda w=w: baseline[0](*w.args, 3))
                if name == "cuda"
                else (lambda w=w, ex=ex: local(*w.args, *ex, 3))
            )
            if name == "tile-cache":

                def runner(w=w, cached_ex=cached_ex):
                    cached_local(*w.args, *cached_ex, 3)

                runner()
                np.testing.assert_allclose(
                    w.args[3].cpu().numpy(), w.a["trace_dstar"][3], atol=1e-7, rtol=0
                )
                reset()
            lg[key] = graph(runner)
            lr[key] = reset
    local_rows = measure_graphs(lg, a.samples, lr)
    summary = dict(
        samples=a.samples,
        batch_items=a.batch_rounds * len(works),
        single=statistics(single),
        amortized=statistics(batches, a.batch_rounds * len(works)),
        local=statistics(local_rows),
        kernels=kernels,
        preparation=prep,
        checks=checks,
        source_hashes={
            str(p): hashlib.sha256(p.read_bytes()).hexdigest()
            for folder in ("src", "scripts")
            for p in Path(folder).rglob("*")
            if p.suffix in (".py", ".cuh")
        },
    )
    (a.output / "summary.json").write_text(json.dumps(summary, indent=2))
    (a.output / "raw.json").write_text(
        json.dumps(dict(single=single, batches=batches, local=local_rows))
    )
    print(
        json.dumps(
            {k: summary[k] for k in ("amortized", "local", "preparation")}, indent=2
        ),
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(__doc__)
    p.add_argument("inputs", nargs="+", type=Path)
    p.add_argument(
        "--variants", nargs="+", default=["inferred", "direct", "reload", "retain"]
    )
    p.add_argument("--trace", action="store_true")
    p.add_argument("--samples", type=int, default=201)
    p.add_argument("--batch-rounds", type=int, default=32)
    p.add_argument("--output", type=Path, required=True)
    run(p.parse_args())
