"""Keep the finite-budget near-edge contact limitation visible; no law changes."""

from pathlib import Path
import json
import argparse
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from vertex_lab.model import Model, ContactSettings
from vertex_lab.runtime import Simulation

parser = argparse.ArgumentParser(__doc__)
parser.add_argument("--output", type=Path, required=True)
parser.add_argument("--model-output", type=Path)
args = parser.parse_args()
if args.output.exists():
    raise FileExistsError(args.output)
if args.model_output and args.model_output.exists():
    raise FileExistsError(args.model_output)
rows = []
for dt, sweeps in [(1 / 240, 10), (1 / 240, 50), (1 / 480, 10)]:
    model = Model.mesh(
        [
            [0, 0, 0.01],
            [0.1, 0, 0.01],
            [0, 0.1, 0.01],
            [0.015, 0.015, 0.013],
            [0.085, 0.015, 0.013],
            [0.015, 0.085, 0.013],
        ],
        [[0, 1, 2], [3, 4, 5]],
        pinned=[0, 1, 2],
        mass=0.001,
        contact=ContactSettings(capacity=256),
    )
    if args.model_output and not rows:
        args.model_output.parent.mkdir(parents=True, exist_ok=True)
        model.save(args.model_output)
    sim = Simulation([model], dt=dt, sweeps=sweeps)
    sim.enable_graph()
    minimum = 1.0
    worst = None
    for step in range(round(0.25 / dt)):
        sim.step()
        q = sim.worlds[0].positions()[3:]
        gap = float(q[:, 2].min() - 0.01)
        if gap < minimum:
            minimum = gap
            v = int(np.argmin(q[:, 2]))
            worst = dict(
                step=step,
                vertex=v + 3,
                position=q[v].tolist(),
                inside_base=bool(
                    q[v, 0] >= 0 and q[v, 1] >= 0 and q[v, 0] + q[v, 1] <= 0.1
                ),
            )
    rows.append(
        dict(
            dt=dt,
            sweeps=sweeps,
            physical_seconds=0.25,
            minimum_height_above_base_m=minimum,
            maximum_radius_shortfall_m=max(0, 0.002 - minimum),
            worst=worst,
            final_positions=q.tolist(),
        )
    )
args.output.parent.mkdir(parents=True, exist_ok=True)
args.output.write_text(json.dumps(rows, indent=2) + "\n")
print(json.dumps(rows, indent=2))
