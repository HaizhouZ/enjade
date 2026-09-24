"""Native per-color and whole-sweep checks for persistent owned tiles."""

import argparse
import json
import sys
import time
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from vertex_lab.resident import make_resident, make_visibility
from vertex_lab.resident_packing import spatial_order, balanced_order, prepare, traffic
from vertex_lab.kernels import SOURCE
from throughput import Work


def run(a):
    a.output.mkdir(parents=True, exist_ok=False)
    original = dict(np.load(a.input))
    order = (
        balanced_order(original["reference"], original["particle_colors"], a.blocks)
        if a.balanced
        else spatial_order(original["reference"], a.blocks)
    )
    arrays, jobs, counts, static, expected = prepare(original, order, a.blocks)
    np.savez(a.output / "input.npz", **arrays)
    w = Work(a.output / "input.npz")

    def to(x):
        return torch.as_tensor(x, device="cuda")

    mask = torch.zeros((w.n, 2), dtype=torch.int32, device="cuda")
    st = to(static)
    for stage in [0, 1]:
        make_visibility(w.n, a.blocks, stage)(w.args[0], st, mask)
    np.testing.assert_array_equal(mask.cpu().numpy(), expected)
    extra = [to(jobs), to(counts), mask, torch.zeros((8, w.n, 10), device="cuda")]
    start = time.perf_counter()
    fn = make_resident(
        w.n,
        a.blocks,
        jobs.shape[2],
        SOURCE,
        vertices=a.vertices,
        threads=a.threads,
        resident=a.variant != "uncached",
        sparse=a.variant == "sparse",
        trace=True,
    )
    (a.output / "kernel.cu").write_text(fn.get_kernel_source())
    print("compile_s", time.perf_counter() - start, flush=True)
    w.reset()
    fn(*w.args, *extra)
    trace = extra[-1].cpu().numpy()
    out = w.output()
    np.savez(
        a.output / "actual.npz",
        trace=trace,
        q=out[0],
        d=out[1],
        t=out[2],
        lam=out[3],
        k=out[4],
    )
    checks = {}
    for name, x, y, tol in [
        ("dstar", trace[:, :, :3], arrays["trace_dstar"], 1e-7),
        ("q", trace[:, :, 3:6], arrays["trace_qout"], 1e-7),
        ("t", trace[:, :, 6], arrays["trace_t"], 5e-6),
        ("dout", trace[:, :, 7:10], arrays["trace_dout"], 1e-7),
        ("dual", out[3], arrays["dual_lam"], 1e-5),
        ("k", out[4], arrays["dual_k"], 1e-4),
    ]:
        checks[name] = float(abs(x - y).max(initial=0))
        print(name, checks[name], flush=True)
        np.testing.assert_allclose(x, y, atol=tol, rtol=0)
    np.testing.assert_array_equal(trace[:, :, 6] < 1, arrays["trace_t"] < 1)
    checks["traffic"] = traffic(arrays, (w.n + a.blocks - 1) // a.blocks, expected)
    (a.output / "checks.json").write_text(json.dumps(checks, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(__doc__)
    p.add_argument("input", type=Path)
    p.add_argument("--balanced", action="store_true")
    p.add_argument("--vertices", type=int, default=16)
    p.add_argument("--threads", type=int, default=128)
    p.add_argument("--blocks", type=int, default=24)
    p.add_argument(
        "--variant", choices=["uncached", "full", "sparse"], default="sparse"
    )
    p.add_argument("--output", type=Path, required=True)
    run(p.parse_args())
