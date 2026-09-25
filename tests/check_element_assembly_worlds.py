"""Same packed layout, distinct world connectivity and canonical block counts."""

import json
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from vertex_lab.model import cloth
from vertex_lab.runtime import Simulation, device
from vertex_lab.element_assembly import plan, corner_plan


models = [cloth(4, ground=False) for _ in range(2)]
for m in models:
    m.contact.self_contact = False
    m.contact.capacity = 128
valid = np.flatnonzero(np.all(models[1].data["edge_indices"] >= 0, axis=1))
e = int(valid[0])
ids = models[1].data["edge_indices"][e]
replacement = next(v for v in range(len(models[1].rest) - 1, -1, -1) if v not in ids)
models[1].data["edge_indices"][e, 0] = replacement
sizes = [len(plan(m.data, len(m.rest))["pairs"]) for m in models]
assert sizes[0] != sizes[1], sizes
batch = Simulation([m.clone() for m in models], sweeps=5, pipeline="element_assembly")
singles = [
    Simulation([m.clone()], sweeps=5, pipeline="element_assembly") for m in models
]
assert len(batch.groups) == 1
for sim in (batch, *singles):
    for w in sim.worlds:
        q = w.positions()
        q[-1] += [0.001, -0.002, 0.003]
        w.args[2].copy_(device(q))
batch.enable_graph()
error = 0.0
for _ in range(3):
    batch.step()
    for i, s in enumerate(singles):
        s.step()
        a, b = batch.worlds[i].positions(), s.worlds[0].positions()
        np.testing.assert_allclose(a, b, rtol=1e-5, atol=1e-7)
        error = max(error, float(abs(a - b).max()))
row = dict(
    canonical_block_counts=sizes,
    max_position_error_m=error,
    steps=3,
    corner_counts=[len(corner_plan(m.data, len(m.rest))[1]) for m in models],
)
Path("results/element-assembly-worlds.json").write_text(
    json.dumps(row, indent=2) + "\n"
)
print(row)
