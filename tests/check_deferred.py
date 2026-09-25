"""Verify every color, including remote DAT endpoints, from native states."""

import argparse
import json
from pathlib import Path
import sys
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from vertex_lab.model import Model
from vertex_lab.runtime import Simulation, device
from vertex_lab.packing import FLOAT
from vertex_lab.deferred_apply import DeferredSweep

parser = argparse.ArgumentParser()
parser.add_argument("--neighborhood", action="store_true")
options = parser.parse_args()
rows = []
model = Model.load("data/original-grasp-v3/model.npz")
for frame in (56, 110, 156):
    a = dict(np.load(f"data/native-probes/probe_{frame}/sweep.npz"))
    sim = Simulation([model.clone(), model.clone()], sweeps=1)
    for w in sim.worlds:
        w.args[2].copy_(device(a["reference"]))
        for key in ("reference", "old_q", "inertia"):
            start = w.header[FLOAT[key]]
            w.args[1][start : start + 3 * w.n].copy_(device(a[key].ravel()))
    batch = sim.runtime_batches[0]
    batch.prepare_material()
    batch.state("reference")
    batch.refresh(first=True)
    group, args, stages, nc = sim.groups[0]
    deferred = DeferredSweep(
        group, stages["dat"], stages["apply"], neighborhood=options.neighborhood
    )
    saved = [x.clone() for x in args]
    expected = []
    truncated = 0
    for color in range(nc):
        for name in ("local", "dat", "apply"):
            stages[name](*args, color)
        expected.append([args[k].clone() for k in (2, 3, 4)])
        truncated += int((args[4] < 1).sum())
    for x, y in zip(args, saved):
        x.copy_(y)
    i, f, q, d, factors, lam, ks = args
    outq, outd, outf = q.clone(), d.clone(), factors.clone()
    di, fi = d, factors
    errors = [0.0] * 3
    for color in range(nc):
        do, fo = (deferred.d, deferred.factors) if color % 2 == 0 else (d, factors)
        if deferred.neighborhood is not None:
            deferred.neighborhood.local(
                color == 0, i, f, q, di, fi, do, fo, lam, ks, color
            )
        else:
            deferred.local[int(color != 0)](i, f, q, di, fi, do, fo, lam, ks, color)
        stages["dat"](i, f, q, do, fo, lam, ks, color)
        deferred.publish(i, f, outq, do, fo, outd, outf)
        for k, value in enumerate((outq, outd, outf)):
            error = float((value - expected[color][k]).abs().max())
            errors[k] = max(errors[k], error)
            torch.testing.assert_close(value, expected[color][k], rtol=1e-4, atol=1e-6)
        di, fi = do, fo
    rows.append(
        dict(
            frame=frame,
            colors=nc,
            worlds=2,
            max_q_d_factor_errors=errors,
            truncated_vertex_colors=truncated,
        )
    )
    print(rows[-1], flush=True)
Path(
    "results/deferred-neighborhood-color-check.json"
    if options.neighborhood
    else "results/deferred-color-check.json"
).write_text(json.dumps(rows, indent=2) + "\n")
