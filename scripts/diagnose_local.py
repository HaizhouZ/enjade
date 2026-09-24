"""Single-expression ablations of the unchanged staged local math.

Generated Python variants are saved with CUDA/SASS evidence under results.
No variant replaces the default implementation. Counts are static instructions,
not executed instructions or attributed time.
"""

import argparse
import ast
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


FOLLOWUPS = {
    "endpoints",
    "scalars",
    "driver-scalars",
    "csr-bounds",
    "usage-default",
    "joint-reduce",
    "preserve-bind",
    "preserve-only",
    "no-unswitch",
    "vertex-state",
    "trunc-incidence",
    "dat32",
    "dat64",
    "apply-tile",
    "vertex-inferred",
    "apply-inferred",
}


def vertex_state_source(source):
    begin = source.index("    # Each thread")
    end = source.index("\n\n@tilelang.jit", begin)
    part = source[begin:end]
    idx_line = (
        "idx = I[I[Field.color_offsets] + color] + (i // 4 * blocks + bx) * 4 + i % 4"
    )
    part = re.sub(r" +" + re.escape(idx_line) + r"\n", "", part)
    guard = "if idx < I[I[Field.color_offsets] + color + 1]:"
    load = "v = I[I[Field.color_ids] + idx]"
    part = part.replace(guard, "if vertex_ids[i, lane] >= 0:", 2)
    part = part.replace(load, "v = vertex_ids[i, lane]", 2)
    part = part.replace(guard, "if vertex_ids[i, 0] >= 0:")
    part = part.replace(load, "v = vertex_ids[i, 0]")
    pattern = r"if \(I\[I\[Field.particle_flags\] \+ v\] & 1\) != 0 and F\[\n\s+I\[Field.particle_mass\] \+ v\n\s+\] != 0:"
    part, count = re.subn(pattern, "if enabled[i, lane] != 0:", part)
    assert count == 3, count
    solve = part.index("    for i in T.Parallel(vertices):")
    body = part[solve:].splitlines()[1:]
    body = [
        "    " + line.replace("vertex_ids[i, 0]", "vertex_ids[i, lane]")
        for line in body
    ]
    part = (
        part[:solve]
        + "    for i, lane in T.Parallel(vertices, adj):\n        if lane == 0:\n"
        + "\n".join(body)
        + "\n"
    )
    init = """    vertex_ids = T.alloc_fragment((vertices, adj), "int32")
    enabled = T.alloc_fragment((vertices, adj), "int32")
    T.annotate_layout({
        vertex_ids: T.Fragment((vertices, adj), forward_fn=lambda i, lane: (i * adj + lane, 0)),
        enabled: T.Fragment((vertices, adj), forward_fn=lambda i, lane: (i * adj + lane, 0)),
    })
    T.fill(vertex_ids, -1)
    T.clear(enabled)
    for i, lane in T.Parallel(vertices, adj):
        idx = I[I[Field.color_offsets] + color] + (i // 4 * blocks + bx) * 4 + i % 4
        if idx < I[I[Field.color_offsets] + color + 1]:
            v = I[I[Field.color_ids] + idx]
            vertex_ids[i, lane] = v
            enabled[i, lane] = T.int32((I[I[Field.particle_flags] + v] & 1) != 0 and F[I[Field.particle_mass] + v] != 0)
"""
    return source[:begin] + init + part + source[end:]


def variant_source(name):
    if name in FOLLOWUPS:
        source = variant_source("tile" if name == "preserve-only" else "bind-incidence")
        if name == "vertex-inferred":
            source = vertex_state_source(variant_source("preserve-bind"))
            start = source.index("    T.annotate_layout({")
            end = source.index("    T.fill(vertex_ids", start)
            source = source[:start] + source[end:]
            source = source.replace(
                "vertex_ids = T.alloc_fragment((vertices, adj),",
                "vertex_ids = T.alloc_fragment((vertices,),",
            )
            source = source.replace(
                "enabled = T.alloc_fragment((vertices, adj),",
                "enabled = T.alloc_fragment((vertices,),",
            )
            source = source.replace("vertex_ids[i, lane]", "vertex_ids[i]").replace(
                "enabled[i, lane]", "enabled[i]"
            )
            start = source.index("    T.fill(vertex_ids")
            end = source.index("    # Each thread", start)
            source = (
                source[:start]
                + source[start:end].replace(
                    "for i, lane in T.Parallel(vertices, adj):",
                    "for i in T.Parallel(vertices):",
                )
                + source[end:]
            )
            start = source.index(
                "    for i, lane in T.Parallel(vertices, adj):\n        if lane == 0:"
            )
            end = source.index("\n\n@tilelang.jit", start)
            body = source[start:end].splitlines()[2:]
            source = (
                source[:start]
                + "    for i in T.Parallel(vertices):\n"
                + "\n".join(line[4:] for line in body)
                + source[end:]
            )
            source = source.replace("hinted: bool = True", "hinted: bool = False")
        elif name == "vertex-state":
            source = vertex_state_source(variant_source("preserve-bind"))
        elif name in ("apply-tile", "apply-inferred"):
            source = variant_source(
                "dat32" if name == "apply-tile" else "vertex-inferred"
            )
            start = source.index("                    # Original DAT")
            begin = source.index(
                "                    for i in T.Parallel(threads):\n                        v = bx * threads + i",
                start,
            )
            end = source.index("                    T.sync_grid()", begin)
            source = (
                source[:begin]
                + """                    for j in T.Parallel(threads * 3):
                        v = bx * threads + j // 3
                        k = j % 3
                        if v < n:
                            delta = D[v, k] * Factors[v]
                            D[v, k] = delta
                            Q[v, k] = F[I[Field.reference] + 3 * v + k] + delta
                            if trace:
                                Trace[c, v, 3 + k] = Q[v, k]
                                Trace[c, v, 7 + k] = delta
                                if k == 0:
                                    Trace[c, v, 6] = Factors[v]
"""
                + source[end:]
            )
        elif name in ("dat32", "dat64"):
            source = variant_source("vertex-state")
            width = int(name[3:])
            begin = source.index("                    # Original DAT")
            end = source.index("                    T.sync_grid()", begin)
            part = source[begin:end]
            part = part.replace("blocks * threads", f"blocks * {width}")
            part = part.replace(") * threads + i", f") * {width} + i")
            part = part.replace(
                "if e < I[Field.candidate_count]:",
                f"if i < {width} and e < I[Field.candidate_count]:",
            )
            source = source[:begin] + part + source[end:]
        elif name == "trunc-incidence":
            source = variant_source("preserve-bind")
            source = re.sub(r"e // ([34])", r"T.truncdiv(e, \1)", source)
            source = re.sub(r"e % ([34])", r"T.truncmod(e, \1)", source)
        elif name == "driver-scalars":
            source = source.replace(
                "dt = F[I[Field.dt]]",
                'dt = T.alloc_var("float32", init=F[I[Field.dt]])',
            )
            source = source.replace(
                '                    flags = T.alloc_local((4,), "int32")',
                '                    flags = T.alloc_local((4,), "int32")\n                    dt_contact = T.alloc_var("float32", init=F[I[Field.dt]])',
            )
            source = source.replace(
                "                                F[I[Field.dt]],",
                "                                dt_contact,",
            )
        elif name == "csr-bounds":
            pattern = r"( +)for step in T.serial\(\n\s+T.ceildiv\(\n\s+I\[I\[Field\.(\w+)_offsets\] \+ v \+ 1\]\n\s+- I\[I\[Field\.\2_offsets\] \+ v\],\n\s+adj,\n\s+\)\n\s+\):"

            def replace(m):
                indent, field = m.groups()
                return (
                    indent
                    + 'start = T.alloc_var("int32", init=I[I[Field.'
                    + field
                    + "_offsets] + v])\n"
                    + indent
                    + 'end = T.alloc_var("int32", init=I[I[Field.'
                    + field
                    + "_offsets] + v + 1])\n"
                    + indent
                    + "for step in T.serial(T.ceildiv(end - start, adj)):"
                )

            source, count = re.subn(pattern, replace, source)
            assert count == 4, count
            source = re.sub(
                r"p = I\[I\[Field\.\w+_offsets\] \+ v\] \+ step",
                "p = start + step",
                source,
            )
            source = re.sub(
                r"if p < I\[I\[Field\.\w+_offsets\] \+ v \+ 1\]:", "if p < end:", source
            )
        elif name == "joint-reduce":
            begin = source.index("    T.reduce_sum(partial, total, dim=1)")
            end = source.index("    for i in T.Parallel(vertices):", begin)
            region = source[begin:end]
            region = region.replace("    T.reduce_sum(partial, total, dim=1)\n", "")
            region = region.replace(
                "    # Reuse the same large fragment. Only the reduced material tile survives.\n",
                "",
            )
            region = region.replace("partial", "contact_partial")
            region = region.replace(
                "    T.clear(contact_partial)",
                '    contact_partial = T.alloc_fragment((vertices, adj, 12), "float32")\n    T.clear(contact_partial)',
            )
            region = region.replace(
                "    T.reduce_sum(contact_partial, contacts, dim=1)",
                "    T.reduce_sum(partial, total, dim=1)\n    T.reduce_sum(contact_partial, contacts, dim=1)",
            )
            source = source[:begin] + region + source[end:]
        elif name in ("preserve-bind", "preserve-only"):
            source = source.replace(
                '        "tl.disable_warp_specialized": True,',
                '        "tl.disable_warp_specialized": True,\n        "tl.if_stmt_binding_inline_replayable_binds": False,',
            )
        elif name == "no-unswitch":
            source = source.replace(
                '        "tl.disable_warp_specialized": True,',
                '        "tl.disable_warp_specialized": True,\n        "tl.disable_loop_unswitching": True,',
            )
        elif name == "usage-default":
            source = source.replace(
                "        tilelang.PassConfigKey.TL_PTXAS_REGISTER_USAGE_LEVEL: 10,\n",
                "",
            )
        return source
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


def math_source(name):
    source = subprocess.check_output(
        ["git", "show", "0e231f8:src/vertex_lab/tile_math.py"], text=True
    )
    if name == "endpoints":
        source, count = re.subn(
            r"^( +)(\w+) = (I\[I\[Field\.\w+\].*\])$",
            r'\1\2 = T.alloc_var("int32", init=\3)',
            source,
            flags=re.M,
        )
        assert count == 6, count
    elif name == "scalars":

        def scalar(m):
            indent, target, value = m.groups()
            if isinstance(ast.parse(value, mode="eval").body, ast.Subscript):
                return indent + target + ' = T.alloc_var("float32", init=' + value + ")"
            return m.group(0)

        source, count = re.subn(
            r"^( +)(\w+) = ([FK]\[.*\])$", scalar, source, flags=re.M
        )
        assert count > 10, count
    return source


def load_variant(name, folder):
    math_name = "_diagnose_math_" + name.replace("-", "_")
    for module_name, filename, source in [
        ("vertex_lab." + math_name, name + "-math.py", math_source(name)),
        (
            "vertex_lab._diagnose_" + name.replace("-", "_"),
            name + ".py",
            variant_source(name).replace(
                "from .tile_math import", "from ." + math_name + " import"
            ),
        ),
    ]:
        path = folder / filename
        path.write_text(source)
        spec = importlib.util.spec_from_file_location(module_name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[module_name] = module
        spec.loader.exec_module(module)
    return module


def run(a):
    a.output.mkdir(parents=True, exist_ok=False)
    works = [Work(p) for p in a.inputs]
    for w in works:
        validate_input(w)
        assert np.bincount(w.a["particle_colors"]).max() <= a.blocks * a.vertices
    baseline = compile_set(works[0].n, CONFIGS["striped320"], ["split", "fused"])
    kernels = {"cuda": baseline[0]}
    modules = {}
    extras = []
    for w in works:
        extras.append(
            [
                torch.zeros((a.blocks, 1), device="cuda", dtype=torch.int32),
                torch.zeros(a.blocks, device="cuda", dtype=torch.int32),
                torch.zeros((a.blocks, w.n), device="cuda", dtype=torch.int32),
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
        print("COMPILING", name, flush=True)
        module = load_variant(name, a.output)
        modules[name] = module
        kernels[name] = module.make_staged(
            works[0].n, SOURCE, blocks=a.blocks, vertices=a.vertices, fused=False
        )
    info = {}
    for name, fn in kernels.items():
        (a.output / (name + ".cu")).write_text(fn.get_kernel_source())
        (a.output / (name + ".host.cu")).write_text(fn.get_host_source())
        info[name] = dict(
            threads=320 if name == "cuda" else a.vertices * 8,
            blocks=24 if name == "cuda" else a.blocks,
            dynamic_shared_bytes=0,
            ptxas_register_usage_level=None
            if name in ("cuda", "usage-default")
            else 10,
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
        for name in a.variants:
            if name in ("dat32", "dat64", "apply-tile"):
                width = 32 if name == "apply-tile" else int(name[3:])
                comparison = compile_set(
                    works[0].n, (24, 320, 8, False, width, True), ["fused"]
                )
                key = "cuda-dat" + str(width)
                sweep_runs[key] = [w.runner(comparison, "fused") for w in works]
                info[key] = dict(threads=320, blocks=24, dynamic_shared_bytes=0)
                (a.output / (key + ".cu")).write_text(comparison[4].get_kernel_source())
        info["cuda-fused"] = dict(threads=320, blocks=24, dynamic_shared_bytes=0)
        (a.output / "cuda-fused.cu").write_text(baseline[4].get_kernel_source())
        for name in a.variants:
            module = modules[name]
            fn = module.make_staged(
                works[0].n, SOURCE, blocks=a.blocks, vertices=a.vertices
            )
            trace = module.make_staged(
                works[0].n, SOURCE, blocks=a.blocks, vertices=a.vertices, trace=True
            )
            kernels[name + "-fused"] = fn
            info[name + "-fused"] = dict(
                threads=a.vertices * 8,
                blocks=a.blocks,
                dynamic_shared_bytes=0,
                ptxas_register_usage_level=None if name == "usage-default" else 10,
            )
            (a.output / (name + "-fused.cu")).write_text(fn.get_kernel_source())
            if a.blocks > 24:
                # The ordinary local grid can run in waves; the cooperative
                # fused grid must fit concurrently before its first invocation.
                preflight = a.output / ("preflight-" + name)
                preflight.mkdir()
                (preflight / (name + "-fused.cu")).write_text(fn.get_kernel_source())
                (preflight / (name + "-trace.cu")).write_text(trace.get_kernel_source())
                (preflight / "summary.json").write_text(
                    json.dumps(
                        {
                            "kernels": {
                                name + "-fused": info[name + "-fused"],
                                name + "-trace": info[name + "-fused"],
                            }
                        }
                    )
                )
                subprocess.run(
                    [
                        sys.executable,
                        "scripts/tile_resources.py",
                        str(preflight),
                        "--resident",
                    ],
                    check=True,
                )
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
    p.add_argument("--blocks", type=int, default=24)
    p.add_argument("--vertices", type=int, default=40)
    p.add_argument("--output", type=Path, required=True)
    run(p.parse_args())
