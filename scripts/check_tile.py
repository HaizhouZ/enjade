"""Component and color-entry oracle for the tile-expressed local solve."""

import sys
import argparse
import json
import time
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from vertex_lab.tile_local import make_local
from throughput import Work
from bench_tile import validate_input

p = argparse.ArgumentParser(__doc__)
p.add_argument("input", type=Path)
p.add_argument("--kind", type=int, default=-1)
p.add_argument("--vertices", type=int, default=16)
p.add_argument("--adjacency", type=int, default=8)
p.add_argument("--threads", type=int, default=128)
p.add_argument("--output", type=Path, required=True)
a = p.parse_args()
a.output.mkdir(parents=True, exist_ok=False)
w = Work(a.input)
validate_input(w)
start = time.perf_counter()
fn = make_local(
    w.n,
    a.vertices,
    a.adjacency,
    a.threads,
    a.kind,
    color_capacity=int(np.bincount(w.a["particle_colors"]).max()),
)
compile_s = time.perf_counter() - start
(a.output / "kernel.cu").write_text(fn.get_kernel_source())
out = torch.zeros((w.n, 12), device="cuda")
oracle = np.load(a.input.with_name("force-oracle.npz")) if a.kind >= 0 else None
rows = []
for c in range(w.nc):
    w.reset()
    w.args[2].copy_(torch.as_tensor(w.a["trace_q"][c], device="cuda"))
    if c:
        w.args[3].copy_(torch.as_tensor(w.a["trace_dout"][c - 1], device="cuda"))
    fn(*w.args, out, c)
    ids = (
        (w.a["particle_colors"] == c)
        & ((w.a["particle_flags"] & 1) != 0)
        & (w.a["particle_mass"] != 0)
    )
    if a.kind >= 0:
        actual = out.cpu().numpy()[ids]
        target = np.concatenate(
            [oracle[f"f_{c}"][:, a.kind], oracle[f"h_{c}"][:, a.kind].reshape(-1, 9)],
            axis=1,
        )[ids]
        row = dict(
            color=c,
            max_force_N=float(abs(actual[:, :3] - target[:, :3]).max()),
            max_H_N_per_m=float(abs(actual[:, 3:] - target[:, 3:]).max()),
        )
        np.testing.assert_allclose(actual[:, :3], target[:, :3], atol=1e-5, rtol=1e-4)
        np.testing.assert_allclose(actual[:, 3:], target[:, 3:], atol=5e-3, rtol=1e-5)
    else:
        actual = w.args[3].cpu().numpy()
        target = w.a["trace_dstar"][c]
        row = dict(color=c, max_displacement_m=float(abs(actual - target).max()))
        np.testing.assert_allclose(actual, target, atol=1e-7, rtol=0)
    rows.append(row)
    print(row, flush=True)
(a.output / "checks.json").write_text(
    json.dumps(
        dict(
            kind=a.kind,
            vertices=a.vertices,
            adjacency=a.adjacency,
            threads=a.threads,
            compile_s=compile_s,
            checks=rows,
        ),
        indent=2,
    )
)
