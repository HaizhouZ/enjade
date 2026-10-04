# ruff: noqa: E402
"""Read-only stage probes on saved migration inputs; no solver changes."""

import sys
from pathlib import Path

sys.path[:0] = ["src", "tests/motosim"]
import json
import argparse
import numpy as np
import torch
from vertex_lab.model import Model
from vertex_lab.runtime import Simulation
from vertex_lab.dual_state_local_pcg import install_dual_state_local_pcg

ap = argparse.ArgumentParser()
ap.add_argument("case", choices=["cloth_sandwich", "cloth_ground_box"])
ap.add_argument("--frame", type=int)
ap.add_argument("--probe-displacement", type=float, default=0)
args = ap.parse_args()
root = Path("results/motosim-migration") / args.case
out = root / ("diagnosis" if args.frame is None else f"diagnosis-frame{args.frame}")
out.mkdir(exist_ok=True)
meta = json.loads((root / "run.json").read_text())
m = Model.load(root / "model.npz")
sim = Simulation(
    [m],
    dt=meta["dt"],
    sweeps=meta["outer"],
    gravity=meta["gravity"],
    cache_capacity=meta["cache_capacity"],
)
install_dual_state_local_pcg(sim, meta["inner"], residual_forwarding=True)
sim.enable_graph()
b = sim.runtime_batches[0]
dual = b.nonlocal_step
pcg = b.compact_local.pcg
frame = args.frame or (36 if args.case == "cloth_sandwich" else 23)
for f in range(1, frame):
    sim.step()
    if f % 10 == 0:
        print("replayed", f, flush=True)
reference = np.load(root / "trajectory.npz")["q"][frame - 1]
print(
    "replay_max_error", np.max(abs(sim.worlds[0].positions() - reference)), flush=True
)
sim.graph = None
rows = []
count = [0]


class Captured(Exception):
    pass


def arr(t):
    return t.detach().cpu().numpy().copy()


def check(stage, force=False):
    diag = arr(pcg.diagnostic)
    row = dict(
        outer=count[0],
        stage=stage,
        diagnostic=diag.tolist(),
        scalars=arr(pcg.scalars).tolist(),
        rf=arr(pcg.rf_scalars).tolist(),
    )
    rows.append(row)
    if diag.any() or force:
        arrays = {
            name: arr(getattr(pcg, name))
            for name in [
                "inverse",
                "body_inverse",
                "residual",
                "direction",
                "action",
                "displacement",
                "history",
                "image",
                "parts",
                "seed_parts",
                "scalars",
                "rf_scalars",
                "diagnostic",
            ]
        }
        arrays.update(trial=arr(dual.trial), anchor=arr(dual.anchor), rhs=rhs[0])
        arrays.update(packed_f=arr(b.args[1]), packed_i=arr(b.args[0]))
        arrays.update(
            {
                k: arr(v)
                for k, v in b.compact_local.values.items()
                if isinstance(v, torch.Tensor)
            }
        )
        np.savez_compressed(out / "failure.npz", **arrays)
        # Freeze this assembly and probe the actual matrix-free operator.
        size = pcg.direction.numel()
        operator = np.empty((size, size), dtype=np.float64)
        for col in range(size):
            pcg.direction.zero_()
            pcg.direction.view(-1)[col] = 1
            pcg.base.matrix_action()
            operator[:, col] = arr(pcg.action).reshape(-1)
        np.save(out / "operator.npy", operator)
        print("operator saved", operator.shape, flush=True)
        print("FIRST_FAILURE", row, flush=True)
        raise Captured()


rhs = [None]
original_init = pcg.initialize


def initialize(*a):
    count[0] += 1
    original_init(*a)
    rhs[0] = arr(pcg.residual)
    check("assembly")


pcg.initialize = initialize
original_reduce = pcg.reduce


def reduce(mode, parity=0):
    original_reduce(mode, parity)
    check("reduce_" + mode)


pcg.reduce = reduce
original_update = pcg.update


def update(*a):
    original_update(*a)
    check("update")


pcg.update = update
original_state = dual.state


def state(mode):
    if mode == "trial_step" and args.probe_displacement:
        displacement = arr(dual.state_args[3])[0, : m.soft_vertex_count]
        peak = float(np.linalg.norm(displacement, axis=1).max())
        print("outer", count[0], "peak displacement", peak, flush=True)
        if peak > args.probe_displacement:
            check("large_displacement", force=True)
    if mode == "anchor_accept":
        q = arr(dual.anchor)[0, : m.soft_vertex_count]
        d = arr(dual.state_args[3])[0, : m.soft_vertex_count]
        fac = arr(dual.state_args[4])[0, : m.soft_vertex_count]
        z = q[:, 2] + fac * d[:, 2]
        v = int(z.argmin())
        rows.append(
            dict(
                outer=count[0],
                stage="dat_accept",
                vertex=v,
                old_z=float(q[v, 2]),
                trial_z=float(arr(dual.trial)[0, v, 2]),
                factor=float(fac[v]),
                accepted_z=float(z[v]),
            )
        )
    original_state(mode)


dual.state = state
try:
    sim.step()
except (Captured, RuntimeError) as e:
    print(type(e).__name__, str(e), flush=True)
(out / "stages.json").write_text(json.dumps(rows, indent=2) + "\n")
print("saved", out, flush=True)
