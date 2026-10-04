# ruff: noqa: E402
"""Read-only CSR workload capture for the profiled sandwich frame."""

import sys
import os

sys.path[:0] = [os.environ.get("VERTEX_LAB_SOURCE", "src")]
import json
from pathlib import Path
import numpy as np
from vertex_lab.model import Model
from vertex_lab.runtime import Simulation
from vertex_lab.dual_state_local_pcg import install_dual_state_local_pcg
from vertex_lab.fields import Field

root = Path("results/motosim-dat-fix/sandwich-20x5")
m = Model.load(root / "model.npz")
sim = Simulation([m], dt=0.01, sweeps=20, gravity=(0, 0, -9.81), cache_capacity=262144)
install_dual_state_local_pcg(sim, 5, residual_forwarding=True)
sim.enable_graph()
for _ in range(10):
    sim.step()
sim.graph = None
b = sim.runtime_batches[0]
w = sim.worlds[0]
pcg = b.compact_local.pcg
original = pcg.initialize
rows = []


def initialize(*args):
    original(*args)
    integer = b.args[0].detach().cpu().numpy().reshape(-1)
    layout = b.compact_local.layout
    offsets = integer[
        layout[Field.contact_offsets] : layout[Field.contact_offsets] + w.n + 1
    ]
    deg = np.diff(offsets)
    inc = integer[
        layout[Field.contact_inc] : layout[Field.contact_inc] + int(offsets[-1])
    ]
    response = b.contact_slots.response[0].cpu().numpy()
    live = np.unique(inc // 4)
    active = (response[3, live] != 0) | (response[4, live] != 0)
    slot = b.contact_slots.tensors
    ids = slot["ids"][0].cpu().numpy()[:, live].T
    weights = slot["weights"][0].cpu().numpy()[:, live].T
    data = slot["data"][0].cpu().numpy()[:, live].T.astype(np.float64)
    state = slot["state"][0].cpu().numpy()[:, live].T.astype(np.float64)
    q = b.compact_local.values["AllQ"][0].cpu().numpy().reshape(-1, 3)
    anchor = b.storage["dual_state_anchor"][0].cpu().numpy().reshape(-1, 3)
    weighted = np.sum(q[np.maximum(ids, 0)] * (weights * (ids >= 0))[..., None], axis=1)
    anchored = np.sum(
        anchor[np.maximum(ids, 0)] * (weights * (ids >= 0))[..., None], axis=1
    )
    depth = data[:, 15] - np.sum(data[:, 3:6] * weighted, axis=1)
    anchor_depth = data[:, 15] - np.sum(data[:, 3:6] * anchored, axis=1)
    eff = np.where(depth < 0, depth, depth - data[:, 14])
    oldn = np.sum(state[:, :3] * data[:, 3:6], axis=1)
    argument = oldn + state[:, 3] * eff
    zero = ~active
    categories = dict(
        separated=int(np.sum(zero & (depth < 0))),
        nonnegative_depth=int(np.sum(zero & (depth >= 0))),
        nonzero_history=int(np.sum(zero & (oldn > 1e-10))),
        anchor_nonnegative_trial_negative=int(
            np.sum(zero & (anchor_depth >= 0) & (depth < 0))
        ),
        activation_disagreement=int(np.sum((argument > 1e-5) & zero)),
        zero_stiffness=int(np.sum(zero & (state[:, 3] == 0))),
        depth_quantiles=np.quantile(depth[zero], [0, 0.5, 1]).tolist(),
        initial_depth_quantiles=np.quantile(data[zero, 14], [0, 0.5, 1]).tolist(),
    )
    rows.append(
        dict(
            outer=len(rows) + 1,
            zero_categories=categories,
            live_slots=len(live),
            nonzero_response_slots=int(active.sum()),
            incidences=int(deg.sum()),
            soft_degrees=deg[: m.soft_vertex_count].tolist(),
            body_degrees=deg[m.soft_vertex_count :].reshape(2, 8).tolist(),
            max_soft_degree=int(deg[: m.soft_vertex_count].max()),
            max_body_degree=int(deg[m.soft_vertex_count :].max()),
        )
    )


pcg.initialize = initialize
sim.step()
reference = np.load(root / "trajectory.npz")["q"][11]
np.testing.assert_array_equal(w.positions(), reference)
Path("results/trial-acceptance-zero-response.json").write_text(
    json.dumps(dict(frame11_bitwise=True, rows=rows), indent=2) + "\n"
)
print("bitwise original frame11; outer, live, active, incidences, max soft/body degree")
for r in rows:
    print(
        *[
            r[k]
            for k in [
                "outer",
                "live_slots",
                "nonzero_response_slots",
                "incidences",
                "max_soft_degree",
                "max_body_degree",
            ]
        ]
    )
print("body degrees first", rows[0]["body_degrees"], "last", rows[-1]["body_degrees"])
