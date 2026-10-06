"""Replay the saved original pre-contact energy regression without retuning."""

# ruff: noqa: E402
import argparse
import json
from pathlib import Path
import sys

import numpy as np

p = argparse.ArgumentParser()
p.add_argument("--source", type=Path, required=True)
p.add_argument("--output", type=Path, required=True)
p.add_argument("--frames", type=int, default=25)
a = p.parse_args()
sys.path.insert(0, str(a.source.resolve()))
from vertex_lab.model import Model
from vertex_lab.runtime import Simulation
from vertex_lab.dual_state_local_pcg import install_dual_state_local_pcg

original = Path("results/two-gripper-tangent-final")
model = Model.load(original / "model.npz")
meta = json.loads((original / "run.json").read_text())
trajectory = np.load(original / "trajectory.npz")
a.output.mkdir(parents=True, exist_ok=False)
model.save(a.output / "model.npz")
sim = Simulation(
    [model],
    dt=meta["dt"],
    sweeps=meta["outer"],
    gravity=meta["gravity"],
    cache_capacity=meta["cache_capacity"],
)
install_dual_state_local_pcg(sim, meta["inner"], residual_forwarding=True)
sim.enable_graph()
world = sim.worlds[0]
q = [world.positions()]
for frame in range(a.frames):
    target = world.joint_control
    target.copy_(target.new_tensor(trajectory["control"][frame]))
    sim.step()
    q.append(world.positions())
q = np.asarray(q)
np.savez_compressed(
    a.output / "trajectory.npz",
    q=q,
    control=trajectory["control"][: a.frames],
    dt=meta["dt"],
)
D = model.data
mu = D["tri_materials"][:, 0].astype(float)
ln = mu + D["tri_materials"][:, 1].astype(float)
alpha = 1 + mu / ln
inv = D["tri_poses"].astype(float)
areas = D["tri_areas"].astype(float)


def energy(x):
    corners = x.astype(float)[D["tri_indices"]]
    f = np.swapaxes(corners[:, 1:] - corners[:, :1], 1, 2) @ inv
    j = np.linalg.norm(np.cross(f[:, :, 0], f[:, :, 1]), axis=1)
    return 0.5 * np.sum(
        areas
        * (
            mu * np.sum(f * f, axis=(1, 2))
            + ln * (j - alpha) ** 2
            - (2 * mu + ln * (1 - alpha) ** 2)
        )
    )


rest = energy(model.rest)
energies = np.asarray([energy(x) - rest for x in q])
report = dict(
    source=str(a.source),
    frames=a.frames,
    outer=meta["outer"],
    inner=meta["inner"],
    dt=meta["dt"],
    rf=True,
    frame15_membrane_J=float(energies[15]),
    max_membrane_J=float(energies.max()),
    frame15_max_z_mm=float(q[15, : model.soft_vertex_count, 2].max() * 1000),
    frame15_mean_z_mm=float(q[15, : model.soft_vertex_count, 2].mean() * 1000),
    membrane_J=energies.tolist(),
)
(a.output / "report.json").write_text(json.dumps(report, indent=2))
print(report, flush=True)
