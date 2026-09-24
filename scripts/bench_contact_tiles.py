# ruff: noqa: E402
"""Current-GPU verification and matched timings for replacing CUDA helpers."""

import argparse
import importlib.util
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from throughput import Work, compile_set, CONFIGS, graph, measure_graphs
from bench_staged import extra_for, statistics
from bench_resident import validate
from vertex_lab.tile_gather import prepare_gather
from vertex_lab.tile_sweep import make_staged
from vertex_lab.tile_contact_stages import make_contact_stage
from vertex_lab.kernels import SOURCE


def previous(folder):
    for part in ("math", "sweep"):
        name = "vertex_lab._before_contact_" + part
        source = subprocess.check_output(
            ["git", "show", f"b2ba1b3:src/vertex_lab/tile_{part}.py"], text=True
        )
        source = source.replace(
            "from .tile_math import", "from ._before_contact_math import"
        )
        path = folder / ("before-" + part + ".py")
        path.write_text(source)
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return module.make_staged


def check(actual, target, tol):
    np.testing.assert_allclose(actual, target, atol=tol, rtol=0)
    return float(np.abs(actual - target).max(initial=0))


def run(a):
    a.output.mkdir(parents=True, exist_ok=False)
    works = [Work(p) for p in a.inputs]
    before = previous(a.output)
    n = works[0].n
    old = before(n, SOURCE)
    new = make_staged(n)
    trace = make_staged(n, trace=True)
    local = make_staged(n, fused=False)
    stages = {s: make_contact_stage(n, s) for s in ("dat", "apply", "dual")}
    baseline = compile_set(n, CONFIGS["striped320"], ["fused", "split"])
    kernels = {
        "before": old,
        "tile": new,
        "trace": trace,
        "local": local,
        "manual": baseline[4],
    }
    info = {}
    for name, fn in kernels.items():
        if name in ("tile", "trace", "local"):
            assert "vl::" not in fn.get_kernel_source()
            assert "namespace vl" not in fn.get_kernel_source()
        (a.output / (name + ".cu")).write_text(fn.get_kernel_source())
        info[name] = dict(
            threads=320,
            blocks=24,
            dynamic_shared_bytes=0,
            ptxas_register_usage_level=None if name == "manual" else 10,
        )
    for name, fn in stages.items():
        (a.output / (name + ".cu")).write_text(fn.get_kernel_source())
    summary = {"kernels": info, "samples": a.samples, "checks": []}
    (a.output / "summary.json").write_text(json.dumps(summary, indent=2))
    subprocess.run(
        [sys.executable, "scripts/tile_resources.py", str(a.output), "--resident"],
        check=True,
    )
    single, resets, batches = (
        {},
        {},
        {k: [] for k in ("manual", "before", "tile", "tile-split")},
    )
    for wi, w in enumerate(works):
        ex = extra_for(w, prepare_gather(w.a), n)
        ex[0] = ex[0][:, :1].contiguous()

        def split(w=w, ex=ex):
            for c in range(w.nc):
                local(*w.args, *ex, c)
                stages["dat"](*w.args, c)
                stages["apply"](*w.args, c)
            stages["dual"](*w.args, 0)

        runners = {
            "manual": w.runner(baseline, "fused"),
            "before": lambda w=w, ex=ex: old(*w.args, *ex, 0),
            "tile": lambda w=w, ex=ex: new(*w.args, *ex, 0),
            "tile-split": split,
        }
        for c in range(w.nc):
            w.reset()
            w.args[2].copy_(torch.as_tensor(w.a["trace_q"][c], device="cuda"))
            if c:
                w.args[3].copy_(
                    torch.as_tensor(w.a["trace_dout"][c - 1], device="cuda")
                )
            local(*w.args, *ex, c)
            err_local = check(w.args[3].cpu().numpy(), w.a["trace_dstar"][c], 1e-7)
            w.args[3].copy_(torch.as_tensor(w.a["trace_dstar"][c], device="cuda"))
            w.args[4].fill_(1)
            stages["dat"](*w.args, c)
            factors = w.args[4].cpu().numpy()
            err_dat = check(factors, w.a["trace_t"][c], 5e-6)
            np.testing.assert_array_equal(factors < 1, w.a["trace_t"][c] < 1)
            stages["apply"](*w.args, c)
            err_q = check(w.args[2].cpu().numpy(), w.a["trace_qout"][c], 1e-7)
            summary["checks"].append(
                dict(frame=wi, color=c, local_m=err_local, dat=err_dat, q_m=err_q)
            )
        oracle = np.load(a.inputs[wi].with_name("dat-oracle.npz"))
        for j in range(3):
            w.args[3].copy_(torch.as_tensor(oracle[f"d_{j}"], device="cuda"))
            w.args[4].fill_(1)
            stages["dat"](*w.args, 0)
            factors = w.args[4].cpu().numpy()
            error = check(factors, oracle[f"t_{j}"], 5e-6)
            np.testing.assert_array_equal(factors < 1, oracle[f"t_{j}"] < 1)
            summary["checks"].append(dict(frame=wi, dat_case=j, factor_error=error))
        w.reset()
        w.args[2].copy_(torch.as_tensor(w.a["trace_qout"][-1], device="cuda"))
        stages["dual"](*w.args, 0)
        summary["checks"].append(
            dict(
                frame=wi,
                dual_N=check(w.args[5].cpu().numpy(), w.a["dual_lam"], 1e-5),
                stiffness=check(w.args[6].cpu().numpy(), w.a["dual_k"], 1e-4),
            )
        )
        for name, fn in runners.items():
            result = validate(w, lambda *args, fn=fn: fn(), [])
            summary["checks"].append(dict(frame=wi, method=name, errors=result))
            w.reset()
            key = f"{name}@{wi}"
            single[key] = graph(fn)
            resets[key] = w.reset
            batches[name].append((w, fn))
        result = validate(w, lambda *args: trace(*w.args, *ex, 0), [ex[-3]], trace=True)
        summary["checks"].append(dict(frame=wi, method="trace", errors=result))
        print("CHECKED", wi, flush=True)
    batch_graphs = {}
    for name, items in batches.items():

        def batch(items=items):
            for _ in range(32):
                for w, fn in items:
                    w.reset()
                    fn()

        batch_graphs[name] = graph(batch)
    rows = measure_graphs(single, a.samples, resets)
    batch_rows = measure_graphs(batch_graphs, a.samples)
    summary.update(
        single=statistics(rows),
        amortized=statistics(batch_rows, 32 * len(works)),
        batch_items=32 * len(works),
    )
    (a.output / "raw.json").write_text(
        json.dumps(dict(single=rows, batches=batch_rows))
    )
    (a.output / "summary.json").write_text(json.dumps(summary, indent=2))
    print(
        json.dumps({k: summary[k] for k in ("single", "amortized")}, indent=2),
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(__doc__)
    p.add_argument("inputs", nargs="+", type=Path)
    p.add_argument("--samples", type=int, default=201)
    p.add_argument("--output", type=Path, required=True)
    run(p.parse_args())
