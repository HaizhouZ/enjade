"""Nsight matching-state material microbenchmark; not a full-step timing."""

# ruff: noqa: E402
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np

p = argparse.ArgumentParser(__doc__)
p.add_argument("--source", type=Path, required=True)
p.add_argument("--output", type=Path, required=True)
a = p.parse_args()
sys.path.insert(0, str(a.source.resolve()))
import vertex_lab.tile_math  # noqa: F401
import torch

spec = importlib.util.spec_from_file_location(
    "check", "tests/motosim/check_membrane_geometry.py"
)
check = importlib.util.module_from_spec(spec)
spec.loader.exec_module(check)
fixture = Path("results/franka-fixture-attribution/replay-9b72057")
m = np.load(fixture / "model.npz")
q = np.load(fixture / "trajectory.npz")["q"][60]
tri = m["tri_indices"]
x = q[tri].astype(float)
f = (x[:, 1:] - x[:, :1]).transpose(0, 2, 1) @ m["tri_poses"].astype(float)
# Preserve the saved deformation gradients. A single common rest map removes
# differing layout/triangle subsets as a confound in this isolated workload.
rest_inverse = m["tri_poses"][0].astype(float)
x = np.ascontiguousarray(
    np.concatenate(
        (np.zeros((len(f), 1, 3)), (f @ np.linalg.inv(rest_inverse)).transpose(0, 2, 1)),
        axis=1,
    ),
    dtype=np.float32,
)
n = len(x)
mu, lam = map(float, m["tri_materials"][0, :2])
out = [
    torch.zeros(shape, device="cuda")
    for shape in ((n, 8, 3), (n, 3, 3), (n, 3, 3, 3), (n, 9, 9), (n, 3, 3, 3))
]
inputs = [torch.from_numpy(x).cuda(), *out]
kernel = check.make_check(n, tuple(rest_inverse.ravel()), directions=5, mu=mu, lam=lam)
for _ in range(3):
    kernel(*inputs)
torch.cuda.synchronize()
graph = torch.cuda.CUDAGraph()
with torch.cuda.graph(graph):
    kernel(*inputs)
torch.cuda.synchronize()
torch.cuda.cudart().cudaProfilerStart()
for _ in range(10):
    graph.replay()
torch.cuda.synchronize()
torch.cuda.cudart().cudaProfilerStop()
assert all(torch.isfinite(v).all() for v in out)
a.output.write_text(
    json.dumps(
        dict(
            source=str(a.source),
            elements=n,
            replays=10,
            frame=60,
            rest_inverse=rest_inverse.tolist(),
            mu=mu,
            lam=lam,
            inputs_sha256=hashlib.sha256(x.tobytes()).hexdigest(),
            workload="Per triangle: 3 corner force/diagonal/inverse evaluations and 5 matrix-free directions per corner. Damping excluded; fixed material frame mapping. Includes diagnostic writes; not full-step runtime.",
        ),
        indent=2,
    )
)
