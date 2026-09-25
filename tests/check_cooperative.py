"""Every cooperative color against the split map on native states."""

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
from vertex_lab.cooperative_sweep import CooperativeSweep

parser = argparse.ArgumentParser()
parser.add_argument("--worlds", type=int, default=2)
parser.add_argument("--frames", type=int, nargs="+", default=[56, 110, 156])
options = parser.parse_args()
rows = []
model = Model.load("data/original-grasp-v3/model.npz")
for frame in options.frames:
    a = dict(np.load(f"data/native-probes/probe_{frame}/sweep.npz"))
    sim = Simulation([model.clone() for _ in range(options.worlds)], sweeps=1)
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
    saved = [x.clone() for x in args]
    expected = []
    for color in range(nc):
        for name in ("local", "dat", "apply"):
            stages[name](*args, color)
        expected.append(
            torch.cat((args[2], args[3], args[4].unsqueeze(-1)), dim=-1).clone()
        )
    expected = torch.stack(expected, dim=1)
    for x, y in zip(args, saved):
        x.copy_(y)
    fused = CooperativeSweep(group, trace=True)
    fused(*args, nc)
    torch.testing.assert_close(fused.trace, expected, rtol=1e-4, atol=1e-6)
    errors = (fused.trace - expected).abs().amax(dim=(0, 1, 2)).cpu().tolist()
    rows.append(
        dict(
            frame=frame,
            worlds=options.worlds,
            max_errors=errors,
            resources=fused.resources,
        )
    )
    print(rows[-1], flush=True)
Path(f"results/cooperative-colors-w{options.worlds}.json").write_text(
    json.dumps(rows, indent=2) + "\n"
)
