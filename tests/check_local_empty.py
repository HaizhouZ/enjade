"""GPU-only empty-material coverage of the new explicit local variants."""

import json
from pathlib import Path
import sys
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from vertex_lab.model import Model, ContactSettings
from vertex_lab.runtime import Simulation

model = Model.mesh(
    [[0.0, 0.0, 0.2]], contact=ContactSettings(capacity=16, self_contact=False)
)
base = Simulation([model], sweeps=2)
base.step()
rows = []
for pipeline in ("incidence", "incidence_expanded", "element_access", "local_staged"):
    sim = Simulation([model], sweeps=2, pipeline=pipeline)
    sim.step()
    torch.testing.assert_close(
        sim.worlds[0].args[2], base.worlds[0].args[2], rtol=0, atol=0
    )
    torch.testing.assert_close(
        sim.worlds[0].velocity, base.worlds[0].velocity, rtol=0, atol=0
    )
    rows.append(dict(pipeline=pipeline, position_velocity_exact=True))
    print(rows[-1], flush=True)
Path("results/local-changes-empty.json").write_text(json.dumps(rows, indent=2) + "\n")
