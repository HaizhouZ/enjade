"""One native sweep with regenerated runtime geometry and native incoming duals."""

import argparse
import json
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from vertex_lab.model import Model
from vertex_lab.runtime import Simulation, device
from vertex_lab.packing import INT, FLOAT

parser = argparse.ArgumentParser()
parser.add_argument("--local-schedule", default="contiguous")
parser.add_argument(
    "--pipeline",
    choices=(
        "split",
        "neighborhood",
        "offsets",
        "stream",
        "assembly",
        "bound",
        "serial",
        "contact_serial",
        "symmetric",
        "four",
        "four_symmetric",
    ),
    default="split",
)
options = parser.parse_args()
rows = []
model = Model.load("data/original-grasp-v3/model.npz")
for frame in (56, 110, 156):
    with np.load(f"data/native-probes/probe_{frame}/sweep.npz") as a:
        sim = Simulation(
            [model],
            dt=float(a["dt"]),
            sweeps=1,
            sparse_apply=options.pipeline == "split",
            pipeline=options.pipeline,
            local_schedule=options.local_schedule,
        )
        w = sim.worlds[0]
        w.args[2].copy_(device(a["reference"]))
        for key in ("reference", "old_q", "inertia"):
            start = w.header[FLOAT[key]]
            w.args[1][start : start + 3 * w.n].copy_(device(a[key].ravel()))
        sim.runtime_batches[0].prepare_material()
        w.refresh(first=True)
        count = int(w.count[1])
        start = w.header[INT["contact_ids"]]
        ids = list(
            map(
                tuple, w.args[0][start : start + 4 * count].cpu().numpy().reshape(-1, 4)
            )
        )
        native = list(map(tuple, a["contact_ids"]))
        order = [native.index(key) for key in ids]
        w.args[5][:count].copy_(device(a["contact_lam"][order]))
        w.args[6][:count].copy_(device(a["contact_params"][order, 0]))
        _, args, stages, nc = sim.groups[0]
        if "local_prepare" in stages:
            stages["local_prepare"](*args)
            stages["local"].prepare_positions(args[2])
        errors = []
        for color in range(nc):
            for name in ("local", "dat", "apply"):
                stages[name](*args, color)
            error = float(abs(w.positions() - a["trace_qout"][color]).max())
            errors.append(error)
            assert error < 1e-6, (frame, color, error)
        stages["dual"](*args, 0)
        row = dict(
            frame=frame,
            max_color_position_error_m=max(errors),
            final_position_error_m=errors[-1],
            dual_error_N=float(
                abs(w.args[5][:count].cpu().numpy() - a["dual_lam"][order]).max(
                    initial=0
                )
            ),
        )
        rows.append(row)
        print(json.dumps(row), flush=True)
Path("results/grasp-prepared-sweep-check.json").write_text(
    json.dumps(rows, indent=2) + "\n"
)
