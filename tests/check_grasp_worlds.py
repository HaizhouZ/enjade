"""Batched regenerated-contact sweeps against the same native state."""

import json
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from vertex_lab.model import Model
from vertex_lab.runtime import Simulation, device
from vertex_lab.packing import INT, FLOAT

model = Model.load("data/original-grasp-v3/model.npz")
with np.load("data/native-probes/probe_110/sweep.npz") as data:
    a = {k: data[k].copy() for k in data.files}
sim = Simulation(
    [model.clone() for _ in range(4)], dt=float(a["dt"]), sweeps=1, sparse_apply=True
)
for w in sim.worlds:
    w.args[2].copy_(device(a["reference"]))
    for key in ("reference", "old_q", "inertia"):
        start = w.header[FLOAT[key]]
        w.args[1][start : start + 3 * w.n].copy_(device(a[key].ravel()))
for batch in sim.runtime_batches:
    batch.prepare_material()
    batch.refresh(first=True)
for w in sim.worlds:
    count = int(w.count[1])
    start = w.header[INT["contact_ids"]]
    ids = list(
        map(tuple, w.args[0][start : start + 4 * count].cpu().numpy().reshape(-1, 4))
    )
    native = list(map(tuple, a["contact_ids"]))
    order = [native.index(key) for key in ids]
    w.args[5][:count].copy_(device(a["contact_lam"][order]))
    w.args[6][:count].copy_(device(a["contact_params"][order, 0]))
errors = []
for group, args, stages, nc in sim.groups:
    for color in range(nc):
        for name in ("local", "dat", "apply"):
            stages[name](*args, color)
        for w in group:
            error = float(abs(w.positions() - a["trace_qout"][color]).max())
            errors.append(error)
            assert error < 1e-6, (color, error)
result = dict(
    worlds=4,
    color_comparisons=len(errors),
    max_position_error_m=max(errors),
    scope="One regenerated-contact sweep against native; not long-trajectory reproducibility.",
)
Path("results/grasp-world-check.json").write_text(json.dumps(result, indent=2) + "\n")
print(json.dumps(result, indent=2))
