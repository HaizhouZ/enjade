"""Single-sweep core latency: shared TileLang arithmetic, split vs fused.

Excludes external collision, predictor, contact preparation/history, transfers,
allocation, restoration, compilation, capture, rendering and diagnostics.
"""

import argparse, json, sys, time, hashlib
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from vertex_lab.packing import pack
from vertex_lab.kernels import compile_kernels


def run(a):
    x = dict(np.load(a.input))
    ip, fp = pack(x)
    n = len(x["reference"])
    nc = int(ip[1])
    to = lambda z: torch.as_tensor(z, device="cuda")
    I, F = to(ip), to(fp)
    Q = to(x["trace_q"][0].copy())
    D = torch.zeros_like(Q)
    Ts = torch.ones(n, device="cuda")
    L = to(x["contact_lam"].copy())
    K = to(x["contact_params"][:, 0].copy())
    args = [I, F, Q, D, Ts, L, K]
    q0 = Q.clone()
    l0 = L.clone()
    k0 = K.clone()

    def reset():
        Q.copy_(q0)
        D.zero_()
        Ts.fill_(1)
        L.copy_(l0)
        K.copy_(k0)

    kernels = compile_kernels(n, a.blocks, a.threads, a.lanes)

    def split():
        for c in range(nc):
            for phase in range(3):
                kernels[phase](*args, c)
        kernels[3](*args, 0)

    def fused():
        kernels[4](*args, 0)

    methods = {"split_host": split, "fused_host": fused}
    graphs = {}
    for name, fn in [("split", split), ("fused", fused)]:
        for _ in range(10):
            reset()
            fn()
        torch.cuda.synchronize()
        reset()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            fn()
        graphs[name] = graph
        methods[name + "_graph"] = graph.replay
    # Exact split/fused oracle for this launch configuration, with continuous color updates.
    outputs = {}
    for name, fn in methods.items():
        reset()
        fn()
        torch.cuda.synchronize()
        outputs[name] = [v.cpu().numpy().copy() for v in [Q, D, Ts, L, K]]
    for name, out in outputs.items():
        for p, q in zip(out, outputs["split_host"]):
            np.testing.assert_array_equal(p, q)
    rows = []
    names = list(methods)
    begin = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    for rep in range(a.repeats):
        order = names[rep % len(names) :] + names[: rep % len(names)]
        for name in order:
            reset()
            torch.cuda.synchronize()
            t = time.perf_counter()
            begin.record()
            methods[name]()
            end.record()
            end.synchronize()
            wall = (time.perf_counter() - t) * 1e6
            gpu = begin.elapsed_time(end) * 1000
            rows.append(
                dict(method=name, repeat=rep, gpu_us=gpu, host_completion_us=wall)
            )
    summary = {}
    for name in names:
        summary[name] = {}
        for metric in ["gpu_us", "host_completion_us"]:
            v = [r[metric] for r in rows if r["method"] == name]
            summary[name][metric] = {
                f"p{q}": float(np.percentile(v, q)) for q in [50, 95, 99]
            }
    a.output.mkdir(parents=True, exist_ok=False)
    (a.output / "samples.json").write_text(json.dumps(rows))
    (a.output / "summary.json").write_text(
        json.dumps(
            dict(
                input=str(a.input.resolve()),
                input_sha256=hashlib.sha256(a.input.read_bytes()).hexdigest(),
                blocks=a.blocks,
                threads=a.threads,
                lanes=a.lanes,
                vertices=n,
                colors=nc,
                dat_candidates=int(ip[2]),
                contact_rows=int(ip[3]),
                repeats=a.repeats,
                exact_variants=True,
                summary=summary,
                scope=__doc__,
            ),
            indent=2,
        )
    )
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(__doc__)
    p.add_argument("input", type=Path)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--blocks", type=int, default=24)
    p.add_argument("--threads", type=int, default=32)
    p.add_argument("--repeats", type=int, default=501)
    p.add_argument("--lanes", type=int, default=1)
    run(p.parse_args())
