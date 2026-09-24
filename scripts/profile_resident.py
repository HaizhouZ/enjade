"""Warm one residency variant for a separately instrumented counter sample."""

import argparse
import sys
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from vertex_lab.resident import make_resident
from vertex_lab.resident_packing import spatial_order, balanced_order, prepare
from vertex_lab.kernels import SOURCE
from throughput import Work
from bench_resident import PLANS

p = argparse.ArgumentParser(__doc__)
p.add_argument("--plan", choices=PLANS, default="balanced24")
p.add_argument("--variant", choices=["uncached", "full", "sparse"], required=True)
a = p.parse_args()
b, v, t, balanced = PLANS[a.plan]
arr = dict(np.load("data/native-probes/probe_56/sweep.npz"))
order = (
    balanced_order(arr["reference"], arr["particle_colors"], b)
    if balanced
    else spatial_order(arr["reference"], b)
)
arr, jobs, counts, static, mask = prepare(arr, order, b)
path = Path("data") / f"profile-{a.plan}-{a.variant}.npz"
np.savez(path, **arr)
w = Work(path)


def to(x):
    return torch.as_tensor(x, device="cuda")


extra = [to(jobs), to(counts), to(mask), torch.zeros((8, w.n, 10), device="cuda")]
fn = make_resident(
    w.n,
    b,
    jobs.shape[2],
    SOURCE,
    vertices=v,
    threads=t,
    resident=a.variant != "uncached",
    sparse=a.variant == "sparse",
)
for _ in range(11):
    w.reset()
    fn(*w.args, *extra)
    torch.cuda.synchronize()
