"""Exact per-color DAT ownership and disjoint-apply checks."""

from pathlib import Path
import sys
import json
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from vertex_lab.model import Model, cloth
from vertex_lab.runtime import Simulation, device
from vertex_lab.packing import FLOAT


def check(model, frame=None):
    s = Simulation([model.clone() for _ in range(4)], dat_fused=True, sweeps=2)
    if frame is not None:
        a = dict(np.load(f"data/native-probes/probe_{frame}/sweep.npz"))
        for w in s.worlds:
            w.args[2].copy_(device(a["reference"]))
            for key in ("reference", "old_q", "inertia"):
                off = w.header[FLOAT[key]]
                w.args[1][off : off + w.n * 3].copy_(device(a[key].ravel()))
    for b in s.runtime_batches:
        b.prepare_material()
        b.refresh(first=True)
    for _, args, stages, nc in s.groups:
        reference = [t.clone() for t in args]
        for color in range(nc):
            for name in ("local", "dat", "apply"):
                stages[name](*reference, color)
            stages["local"](*args, color)
            stages["dat_apply"](*args, color)
            for k in [2, 3, 4]:
                torch.testing.assert_close(args[k], reference[k], rtol=0, atol=0)
    return dict(frame=frame, worlds=4, exact_colors=nc)


if __name__ == "__main__":
    model = Model.load("data/original-grasp-v3/model.npz")
    rows = [check(model, frame) for frame in [56, 110, 156]] + [
        check(cloth(3, ground=False))
    ]
    Path("results/dat-fusion-check.json").write_text(json.dumps(rows, indent=2) + "\n")
    print(json.dumps(rows, indent=2))
