"""Native color oracle and split/fused TileLang equivalence, outside timing."""

import argparse
import json
from pathlib import Path
import sys
import time
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from vertex_lab.packing import pack
from vertex_lab.kernels import compile_kernels


def check(path, output, blocks=24, threads=32, lanes=1):
    a = dict(np.load(path))
    ip, fp = pack(a)
    device = "cuda"

    def tensor(a):
        return torch.as_tensor(a, device=device)

    I = tensor(ip)
    F = tensor(fp)
    Q = tensor(a["trace_q"][0].copy())
    D = torch.zeros_like(Q)
    Ts = torch.ones(len(Q), device=device)
    Lam = tensor(a["contact_lam"].copy())
    Ks = tensor(a["contact_params"][:, 0].copy())
    args = [I, F, Q, D, Ts, Lam, Ks]
    started = time.perf_counter()
    kernels = compile_kernels(len(Q), blocks, threads, lanes)
    torch.cuda.synchronize()
    compile_s = time.perf_counter() - started
    output.mkdir(parents=True, exist_ok=True)
    for i, k in enumerate(kernels):
        (output / f"kernel-{i}.cu").write_text(k.get_kernel_source())

    def restore():
        Q.copy_(tensor(a["trace_q"][0]))
        D.zero_()
        Ts.fill_(1)
        Lam.copy_(tensor(a["contact_lam"]))
        Ks.copy_(tensor(a["contact_params"][:, 0].copy()))

    def stats(x, y):
        d = np.asarray(x, dtype=float) - np.asarray(y, dtype=float)
        return dict(
            max_abs=float(abs(d).max(initial=0)),
            rms=float(np.sqrt(np.mean(d * d))) if d.size else 0.0,
        )

    reports = []
    # Isolate each native color input to avoid attributing accumulated error to a component.
    for c in range(int(ip[1])):
        Q.copy_(tensor(a["trace_q"][c]))
        D.zero_() if c == 0 else D.copy_(tensor(a["trace_dout"][c - 1]))
        kernels[0](*args, c)
        cand = D.cpu().numpy()
        local = stats(cand, a["trace_dstar"][c])
        D.copy_(tensor(a["trace_dstar"][c]))
        Ts.fill_(1)
        kernels[1](*args, c)
        dat = stats(Ts.cpu().numpy(), a["trace_t"][c])
        kernels[2](*args, c)
        pos = stats(Q.cpu().numpy(), a["trace_qout"][c])
        reports.append(
            dict(
                color=c,
                local_displacement_m=local,
                DAT_factor=dat,
                DAT_position_m=pos,
                truncated=int(np.sum(a["trace_t"][c] < 1)),
            )
        )
    restore()
    for c in range(int(ip[1])):
        for phase in range(3):
            kernels[phase](*args, c)
    kernels[3](*args, 0)
    split = [x.cpu().numpy().copy() for x in [Q, D, Ts, Lam, Ks]]
    restore()
    kernels[4](*args, 0)
    fused = [x.cpu().numpy().copy() for x in [Q, D, Ts, Lam, Ks]]
    for x in fused:
        assert np.isfinite(x).all()
    diff = {
        name: stats(x, y)
        for name, x, y in zip(["q", "d", "t", "lambda", "k"], split, fused)
    }
    report = dict(
        input=str(path),
        blocks=blocks,
        threads=threads,
        lanes=lanes,
        compile_s=compile_s,
        colors=reports,
        split_fused=diff,
        native_final_position_m=stats(fused[0], a["trace_qout"][-1]),
        native_final_lambda_N=stats(fused[3], a["dual_lam"]),
        native_final_k=stats(fused[4], a["dual_k"]),
    )
    (output / "checks.json").write_text(json.dumps(report, indent=2))
    np.savez_compressed(
        output / "outputs.npz",
        **{name: x for name, x in zip(["q", "d", "t", "lambda", "k"], fused)},
    )
    print(json.dumps(report, indent=2), flush=True)
    # FP32 native-oracle gates: about a few world-coordinate ulps; absolute SI units.
    assert max(r["local_displacement_m"]["max_abs"] for r in reports) < 1e-7
    assert max(r["DAT_factor"]["max_abs"] for r in reports) < 5e-6
    assert report["native_final_position_m"]["max_abs"] < 1e-7
    assert report["native_final_lambda_N"]["max_abs"] < 1e-5
    assert report["native_final_k"]["max_abs"] < 1e-4
    assert all(r["max_abs"] == 0 for r in diff.values()), "Split and fused differ"
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(__doc__)
    p.add_argument("input", type=Path)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--blocks", type=int, default=24)
    p.add_argument("--threads", type=int, default=32)
    p.add_argument("--lanes", type=int, default=1)
    a = p.parse_args()
    check(a.input, a.output, a.blocks, a.threads, a.lanes)
