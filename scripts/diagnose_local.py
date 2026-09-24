"""Single-expression ablations of the unchanged staged local math.

Generated Python variants are saved with CUDA/SASS evidence under results.
No variant replaces the default implementation. Counts are static instructions,
not executed instructions or attributed time.
"""

import argparse
from collections import Counter
import hashlib
import importlib.util
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from throughput import Work, compile_set, CONFIGS, graph, measure_graphs
from bench_staged import statistics
from bench_tile import validate_input
from vertex_lab.kernels import SOURCE
from vertex_lab import tile_sweep


def variant_source(name):
    source = subprocess.check_output(
        ["git", "show", "a1f109c:src/vertex_lab/tile_sweep.py"], text=True
    )
    if name in ("bind-incidence", "bind-lane-loop"):
        source, count = re.subn(
            r"e = (I\[I\[Field\.\w+_inc\] \+ p\])",
            r'e = T.alloc_var("int32", init=\1)',
            source,
        )
        assert count == 4
    elif name == "bind-vertex":
        old = "v = I[I[Field.color_ids] + idx]"
        assert source.count(old) == 3
        source = source.replace(
            old, 'v = T.alloc_var("int32", init=I[I[Field.color_ids] + idx])'
        )
    else:
        assert name == "tile"
    if name == "bind-lane-loop":
        # Each adjacency lane executes exactly its own CSR entries. The old
        # group-wide trip count plus per-iteration guard has identical visits.
        source, count = re.subn(
            r"(- I\[I\[Field\.\w+_offsets\] \+ v\]),\n(\s+)adj,",
            r"\1 - lane_count,\n\2adj,",
            source,
        )
        assert count == 4
        source = re.sub(
            r"( +)for i, lane in T.Parallel\(vertices, adj\):",
            r'\1for i, lane in T.Parallel(vertices, adj):\n\1    lane_count = T.alloc_var("int32", init=lane)',
            source,
        )
        lines = source.splitlines()
        result = []
        unindent = None
        for line in lines:
            if re.match(r"\s+if p < I\[I\[Field\.\w+_offsets\] \+ v \+ 1\]:", line):
                unindent = len(line) - len(line.lstrip())
                continue
            if unindent is not None:
                if line.strip() and len(line) - len(line.lstrip()) <= unindent:
                    unindent = None
                else:
                    line = line[4:]
            result.append(line)
        source = "\n".join(result) + "\n"
    return source


def run(a):
    a.output.mkdir(parents=True, exist_ok=False)
    works = [Work(p) for p in a.inputs]
    for w in works:
        validate_input(w)
        assert np.bincount(w.a["particle_colors"]).max() <= 960
    baseline = compile_set(works[0].n, CONFIGS["striped320"], ["split", "fused"])
    kernels = {"cuda": baseline[0]}
    modules = {}
    extras = []
    for w in works:
        extras.append(
            [
                torch.zeros((24, 1), device="cuda", dtype=torch.int32),
                torch.zeros(24, device="cuda", dtype=torch.int32),
                torch.zeros((24, w.n), device="cuda", dtype=torch.int32),
                torch.zeros((8, w.n, 10), device="cuda"),
                torch.zeros((w.n, 12), device="cuda"),
                torch.full(
                    (len(w.a["contact_lam"]) * 4, 4),
                    -1,
                    device="cuda",
                    dtype=torch.int32,
                ),
            ]
        )
    for name in a.variants:
        path = a.output / (name + ".py")
        path.write_text(variant_source(name))
        spec = importlib.util.spec_from_file_location(
            "vertex_lab._diagnose_" + name.replace("-", "_"), path
        )
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        modules[name] = module
        kernels[name] = module.make_staged(works[0].n, SOURCE, fused=False)
    info = {}
    for name, fn in kernels.items():
        (a.output / (name + ".cu")).write_text(fn.get_kernel_source())
        (a.output / (name + ".host.cu")).write_text(fn.get_host_source())
        info[name] = dict(
            threads=320,
            blocks=24,
            dynamic_shared_bytes=0,
            ptxas_register_usage_level=None if name == "cuda" else 10,
        )
    graphs, resetters, checks = {}, {}, []
    for wi, (w, ex) in enumerate(zip(works, extras)):
        for c in range(w.nc):
            q = torch.as_tensor(w.a["trace_q"][c], device="cuda")
            d = (
                torch.zeros_like(q)
                if c == 0
                else torch.as_tensor(w.a["trace_dout"][c - 1], device="cuda")
            )

            def reset(w=w, q=q, d=d):
                w.reset()
                w.args[2].copy_(q)
                w.args[3].copy_(d)

            for name, fn in kernels.items():

                def call(w=w, ex=ex, fn=fn, c=c, name=name):
                    fn(*w.args, c) if name == "cuda" else fn(*w.args, *ex, c)

                reset()
                call()
                out = w.args[3].cpu().numpy()
                np.testing.assert_allclose(
                    out, w.a["trace_dstar"][c], atol=1e-7, rtol=0
                )
                checks.append(
                    dict(
                        name=name,
                        frame=int(a.inputs[wi].parent.name.split("_")[-1]),
                        color=c,
                        max_d_m=float(abs(out - w.a["trace_dstar"][c]).max()),
                    )
                )
                if c in a.colors:
                    reset()
                    key = f"{name}@{wi}/c{c}"
                    graphs[key] = graph(call)
                    resetters[key] = reset
    print("Checks passed:", len(checks), flush=True)
    rows = measure_graphs(graphs, a.samples, resetters)
    summary = dict(
        kernels=info,
        checks=checks,
        samples=a.samples,
        local=statistics(rows),
        inputs=[str(p) for p in a.inputs],
        source_sha256=hashlib.sha256(
            Path(tile_sweep.__file__).read_bytes()
        ).hexdigest(),
    )
    if a.sweeps:
        from bench_resident import validate

        sweep_runs = {
            "cuda-fused": [w.runner(baseline, "fused") for w in works],
            "cuda-split": [w.runner(baseline, "split") for w in works],
        }
        sweep_checks = []
        info["cuda-fused"] = dict(threads=320, blocks=24, dynamic_shared_bytes=0)
        (a.output / "cuda-fused.cu").write_text(baseline[4].get_kernel_source())
        for name in a.variants:
            module = modules[name]
            fn = module.make_staged(works[0].n, SOURCE)
            trace = module.make_staged(works[0].n, SOURCE, trace=True)
            kernels[name + "-fused"] = fn
            info[name + "-fused"] = dict(
                threads=320,
                blocks=24,
                dynamic_shared_bytes=0,
                ptxas_register_usage_level=10,
            )
            (a.output / (name + "-fused.cu")).write_text(fn.get_kernel_source())
            for wi, (w, ex) in enumerate(zip(works, extras)):
                for label, f, traced in [("fused", fn, False), ("trace", trace, True)]:
                    errors = validate(
                        w,
                        lambda *unused, w=w, ex=ex, f=f: f(*w.args, *ex, 0),
                        [ex[3]] if traced else [],
                        traced,
                    )
                    sweep_checks.append(
                        dict(name=name + "/" + label, frame=wi, errors=errors)
                    )
            sweep_runs[name + "-fused"] = [
                lambda w=w, ex=ex, fn=fn: fn(*w.args, *ex, 0)
                for w, ex in zip(works, extras)
            ]
            local = kernels[name]

            def split(w, ex, local):
                for c in range(w.nc):
                    local(*w.args, *ex, c)
                    baseline[1](*w.args, c)
                    baseline[2](*w.args, c)
                baseline[3](*w.args, 0)

            sweep_runs[name + "-split"] = [
                lambda w=w, ex=ex, local=local: split(w, ex, local)
                for w, ex in zip(works, extras)
            ]
        sg, sr, bg = {}, {}, {}
        for name, fs in sweep_runs.items():
            for wi, (w, fn) in enumerate(zip(works, fs)):
                errors = validate(w, lambda *unused, fn=fn: fn(), [])
                sweep_checks.append(dict(name=name, frame=wi, errors=errors))
                w.reset()
                key = f"{name}@{wi}"
                sg[key] = graph(fn)
                sr[key] = w.reset

            def batch(fs=fs):
                for _ in range(32):
                    for w, fn in zip(works, fs):
                        w.reset()
                        fn()

            bg[name] = graph(batch)
        print("Sweep checks passed:", len(sweep_checks), flush=True)
        single = measure_graphs(sg, a.samples, sr)
        batches = measure_graphs(bg, a.samples)
        summary.update(
            single=statistics(single),
            amortized=statistics(batches, 32 * len(works)),
            sweep_checks=sweep_checks,
            batch_items=32 * len(works),
        )
        (a.output / "sweep-raw.json").write_text(
            json.dumps(dict(single=single, batches=batches))
        )
        print(
            json.dumps({k: summary[k] for k in ("single", "amortized")}, indent=2),
            flush=True,
        )
    (a.output / "summary.json").write_text(json.dumps(summary, indent=2))
    (a.output / "raw.json").write_text(json.dumps(rows))
    print(json.dumps(summary["local"], indent=2), flush=True)
    subprocess.run(
        [sys.executable, "scripts/tile_resources.py", str(a.output), "--resident"],
        check=True,
    )
    disasm = shutil.which("nvdisasm") or str(
        Path(torch.__file__).resolve().parents[1] / "nvidia/cu13/bin/nvdisasm"
    )
    counts = {}
    for name in info:
        sass = subprocess.check_output(
            [disasm, str(a.output / (name + ".cubin"))], text=True
        )
        (a.output / (name + ".sass")).write_text(sass)
        counts[name] = dict(
            Counter(
                re.findall(
                    r"/\*[0-9a-f]+\*/\s+(?:@!?P\d+\s+)?([A-Z][A-Z0-9.]*)\s", sass
                )
            )
        )
    (a.output / "instructions.json").write_text(json.dumps(counts, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(__doc__)
    p.add_argument("inputs", nargs="+", type=Path)
    p.add_argument(
        "--variants", nargs="+", default=["tile", "bind-incidence", "bind-vertex"]
    )
    p.add_argument("--colors", type=int, nargs="+", default=[3])
    p.add_argument("--samples", type=int, default=201)
    p.add_argument("--sweeps", action="store_true")
    p.add_argument("--output", type=Path, required=True)
    run(p.parse_args())
