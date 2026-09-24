"""Sustained prepared-sweep workload; never a physical-step throughput claim.

Every work item restores the exact native color-entry state on device, executes
one complete sweep/dual, and uses the native refreshed inputs. Restores are
included in throughput graphs; no host sync occurs between work items. This
avoids falsely extending frozen contacts into subsequent physical iterations.
"""

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from vertex_lab.packing import pack
from vertex_lab.kernels import make_kernel, make_membership, SOURCE

CONFIGS = {
    "base": (24, 256, 8, False, 0),
    "striped256": (24, 256, 8, False, 0, True),
    "striped320": (24, 320, 8, False, 0, True),
    "striped384": (24, 384, 8, False, 0, True),
    "striped320s": (24, 320, 8, True, 32, True),
    "b24t320": (24, 320, 8, False, 0),
    "b24t384": (24, 384, 8, False, 0),
    "b24t320s": (24, 320, 8, True, 32),
    "sparse": (24, 256, 8, True, 0),
    "spread": (24, 256, 8, True, 32),
    "lanes4": (24, 256, 4, True, 32),
    "b32t128": (32, 128, 4, True, 32),
    "b48t128": (48, 128, 4, True, 32),
    "b48l8": (48, 128, 8, True, 32),
    "b24t128": (24, 128, 4, True, 32),
}
MODES = {
    "split": [0, 1, 2, 3],
    "partial": [0, 6, 3],
    "color": [5, 3],
    "fused": [4],
    "owned": [7],
    "owned_split": [0, 8, 3],
    "owned_refresh": [9, 7],
}


class Work:
    def __init__(self, path):
        self.a = dict(np.load(path))
        a = self.a
        ip, fp = pack(a)
        self.n, self.nc = int(ip[0]), int(ip[1])
        to = lambda a: torch.as_tensor(a, device="cuda")
        self.q0 = to(a["trace_q"][0].copy())
        self.l0 = to(a["contact_lam"].copy())
        self.k0 = to(a["contact_params"][:, 0].copy())
        self.args = [
            to(ip),
            to(fp),
            self.q0.clone(),
            torch.zeros_like(self.q0),
            torch.ones(self.n, device="cuda"),
            self.l0.clone(),
            self.k0.clone(),
        ]
        assert np.array_equal(a["trace_q"][0], a["reference"])

    def reset(self):
        _, _, q, d, t, l, k = self.args
        q.copy_(self.q0)
        d.zero_()
        t.fill_(1)
        l.copy_(self.l0)
        k.copy_(self.k0)

    def output(self):
        return [v.cpu().numpy().copy() for v in self.args[2:]]

    def runner(self, kernels, method):
        def run():
            if method == "owned_refresh":
                kernels[9](self.args[0])
                kernels[7](*self.args, 0)
            elif method in ("fused", "owned"):
                kernels[MODES[method][0]](*self.args, 0)
            else:
                steps = MODES[method][:-1]
                for c in range(self.nc):
                    for mode in steps:
                        kernels[mode](*self.args, c)
                kernels[3](*self.args, 0)

        return run


def compile_set(n, config, methods):
    b, t, l, s, w, *extra = config
    striped = bool(extra[0]) if extra else False
    modes = sorted(set(m for method in methods for m in MODES[method]))
    return {
        m: (
            make_membership(n, SOURCE)
            if m == 9
            else make_kernel(n, m, b, t, l, SOURCE, s, w, striped)
        )
        for m in modes
    }


def graph(fn):
    fn()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    return g


def measure_graphs(graphs, repeats, resetters=None):
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    names = list(graphs)
    rows = []
    for i in range(repeats):
        for name in names[i % len(names) :] + names[: i % len(names)]:
            if resetters is not None:
                resetters[name]()
                torch.cuda.synchronize()
            t = time.perf_counter()
            start.record()
            graphs[name].replay()
            end.record()
            end.synchronize()
            rows.append(
                dict(
                    name=name,
                    repeat=i,
                    gpu_us=start.elapsed_time(end) * 1000,
                    host_us=(time.perf_counter() - t) * 1e6,
                )
            )
    return rows


def main(a):
    a.output.mkdir(parents=True, exist_ok=False)
    sources = {
        str(p): hashlib.sha256(p.read_bytes()).hexdigest()
        for folder in ["src", "scripts", "tests"]
        for p in Path(folder).rglob("*")
        if p.suffix in (".py", ".cuh")
    }
    works = [Work(p) for p in a.inputs]
    if a.profile:
        ks = compile_set(works[0].n, CONFIGS[a.configs[0]], [a.profile])
        fn = works[0].runner(ks, a.profile)
        for _ in range(10):
            works[0].reset()
            fn()
        torch.cuda.synchronize()
        works[0].reset()
        fn()
        torch.cuda.synchronize()
        return
    baseline = compile_set(works[0].n, CONFIGS["base"], ["split"])
    expected = []
    for w in works:
        w.reset()
        w.runner(baseline, "split")()
        out = w.output()
        expected.append(out)
        np.testing.assert_allclose(out[0], w.a["trace_qout"][-1], atol=1e-7, rtol=0)
        np.testing.assert_allclose(out[3], w.a["dual_lam"], atol=1e-5, rtol=0)
    allgraphs = {}
    singlegraphs = {}
    coregraphs = {}
    resetters = {}
    checks = []
    builds = {}
    for cfg in a.configs:
        began = time.perf_counter()
        ks = compile_set(works[0].n, CONFIGS[cfg], a.methods)
        builds[cfg] = time.perf_counter() - began
        folder = a.output / cfg
        folder.mkdir()
        for mode, k in ks.items():
            (folder / f"kernel-{mode}.cu").write_text(k.get_kernel_source())
        for method in a.methods:
            name = cfg + "/" + method
            maxerrs = []
            for w, ref in zip(works, expected):
                w.reset()
                w.runner(ks, method)()
                out = w.output()
                for arr in out:
                    assert np.isfinite(arr).all()
                # Layout reassociation gets the same SI gates as native oracle.
                for j, (actual, target) in enumerate(zip(out, ref)):
                    np.testing.assert_allclose(
                        actual, target, atol=[1e-7, 1e-7, 5e-6, 1e-5, 1e-4][j], rtol=0
                    )
                if CONFIGS[cfg][2] == 8:
                    for actual, target in zip(out, ref):
                        np.testing.assert_array_equal(actual, target)
                maxerrs.append(
                    [float(np.max(abs(x - y), initial=0)) for x, y in zip(out, ref)]
                )
            checks.append(
                dict(
                    name=name,
                    max_errors=maxerrs,
                    exact=all(max(e) == 0 for e in maxerrs),
                )
            )
            runners = [w.runner(ks, method) for w in works]

            def batch():
                for _ in range(a.batch):
                    for w, fn in zip(works, runners):
                        w.reset()
                        fn()

            allgraphs[name] = graph(batch)

            # Reset-inclusive single prepared sweep; report separately.
            def single():
                works[0].reset()
                runners[0]()

            singlegraphs[name] = graph(single)
            if a.core_repeats:
                for path, w, fn in zip(a.inputs, works, runners):
                    key = name + "@" + path.parent.name
                    coregraphs[key] = graph(fn)
                    resetters[key] = w.reset
            print("VERIFIED", name, "exact", checks[-1]["exact"], flush=True)
    rows = measure_graphs(allgraphs, a.repeats)
    singles = measure_graphs(singlegraphs, a.single_repeats)
    core = measure_graphs(coregraphs, a.core_repeats, resetters) if coregraphs else []
    core_summary = {
        name: {
            f"p{p}": float(
                np.percentile([r["gpu_us"] for r in core if r["name"] == name], p)
            )
            for p in [50, 95, 99]
        }
        for name in coregraphs
    }
    summary = {}
    for name in allgraphs:
        v = np.array([r["gpu_us"] for r in rows if r["name"] == name])
        sv = np.array([r["gpu_us"] for r in singles if r["name"] == name])
        workitems = a.batch * len(works)
        summary[name] = dict(
            batch_gpu_us={f"p{p}": float(np.percentile(v, p)) for p in [50, 95, 99]},
            amortized_us_per_sweep=float(np.median(v) / workitems),
            sweeps_per_s=float(workitems * 1e6 / np.median(v)),
            single_reset_inclusive_gpu_us={
                f"p{p}": float(np.percentile(sv, p)) for p in [50, 95, 99]
            },
        )
    report = dict(
        scope=__doc__,
        inputs=[
            dict(
                path=str(p.resolve()), sha256=hashlib.sha256(p.read_bytes()).hexdigest()
            )
            for p in a.inputs
        ],
        configs={k: CONFIGS[k] for k in a.configs},
        batch_cycles=a.batch,
        work_items=a.batch * len(works),
        repeats=a.repeats,
        core_latency_gpu_us=core_summary,
        source_hashes=sources,
        builds_s=builds,
        checks=checks,
        summary=summary,
        environment=dict(torch=torch.__version__, device=torch.cuda.get_device_name()),
    )
    (a.output / "summary.json").write_text(json.dumps(report, indent=2))
    (a.output / "samples.json").write_text(
        json.dumps(dict(batch=rows, single=singles, core=core))
    )
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(__doc__)
    p.add_argument("inputs", type=Path, nargs="+")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--configs", nargs="+", default=["base", "sparse", "spread"])
    p.add_argument(
        "--methods", nargs="+", default=["split", "partial", "color", "fused"]
    )
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--repeats", type=int, default=101)
    p.add_argument("--single-repeats", type=int, default=101)
    p.add_argument("--core-repeats", type=int, default=0)
    p.add_argument("--profile", choices=MODES)
    main(p.parse_args())
