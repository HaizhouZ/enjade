# ruff: noqa: E402
"""Finite-budget sliding and oblique rigid impact using the production solver."""

import json
from pathlib import Path
import sys

sys.path[:0] = ["src", "tests/body"]
import numpy as np
from check_rigid import box
from box_oracle import separating_gap
from vertex_lab.model.body_model import rotation
from vertex_lab.model.model import Model
from vertex_lab.solver.runtime import Simulation
from vertex_lab.solver.dual_state_local_pcg import install_dual_state_local_pcg


def run(kind):
    if kind == "slide":
        bodies = [box(center=(0, 0, 0.021))]
        bodies[0].velocity[:] = [0.3, 0, 0]
        planes, gravity = [(0, 0, 1, 0)], (0, 0, -9.81)
    else:
        bodies = [box(center=(-0.05, -0.006, 0)), box(center=(0.05, 0.006, 0))]
        bodies[0].velocity[:] = [0.4, 0.02, 0]
        bodies[1].velocity[:] = [-0.4, -0.02, 0]
        planes, gravity = [], (0, 0, 0)
    model = Model.mesh([], bodies=bodies, planes=planes)
    model.contact.capacity = 1024
    model.contact.stiffness = 1600
    model.contact.beta = 1000
    model.contact.friction = 0.4
    sim = Simulation(
        [model], dt=1 / 120, sweeps=20, gravity=gravity, cache_capacity=8192
    )
    install_dual_state_local_pcg(sim, 5, residual_forwarding=True)
    sim.enable_graph()
    path, velocities, peak_contacts = [], [], 0
    for _ in range(120):
        sim.step()
        world = sim.worlds[0]
        path.append(world.body_pose.cpu().numpy().copy())
        velocities.append(world.body_velocity.cpu().numpy().copy())
        peak_contacts = max(peak_contacts, len(world.contact_snapshot()["ids"]))
    path, velocities = np.array(path), np.array(velocities)
    assert np.isfinite(path).all() and np.isfinite(velocities).all()
    result = dict(case=kind, frames=120, peak_contacts=peak_contacts)
    if kind == "slide":
        result.update(
            final_speed_m_s=float(np.linalg.norm(velocities[-1, 0])),
            displacement_m=float(path[-1, 0, 0]),
            min_vertex_height_m=float(world.args[2][:, 2].min()),
        )
        assert result["min_vertex_height_m"] >= -2e-6
        assert 0 < result["displacement_m"] < 0.3
        assert result["final_speed_m_s"] < 0.03
    else:
        gaps = []
        for poses in path:
            matrices = [rotation(p[3:]) for p in poses]
            points = [
                b.points @ r.T + p[:3] for b, r, p in zip(bodies, matrices, poses)
            ]
            gaps.append(separating_gap(points, matrices))
        assert min(gaps) >= -2e-6, min(gaps)
        momentum = 0.1 * velocities.sum(axis=1)
        result.update(
            min_rigid_gap_m=min(gaps),
            max_total_linear_momentum_kg_m_s=float(
                np.linalg.norm(momentum, axis=1).max()
            ),
            final_center_separation_m=float(
                np.linalg.norm(path[-1, 1, :3] - path[-1, 0, :3])
            ),
            max_rotation_radians=float(
                (2 * np.arccos(np.clip(np.abs(path[:, :, 3]), 0, 1))).max()
            ),
        )
        assert peak_contacts > 0
        assert result["final_center_separation_m"] > 0.035
        assert result["max_rotation_radians"] > 0.01
        # DAT acceptance can alter momentum: record the absolute defect rather
        # than claiming exact conservation from the symmetric contact operator.
    root = Path("results/multi-rigid-body-design")
    np.savez_compressed(root / (kind + ".npz"), poses=path, velocities=velocities)
    print(result, flush=True)
    return result


if __name__ == "__main__":
    results = [run(kind) for kind in ("slide", "impact")]
    Path("results/multi-rigid-body-design/motion.json").write_text(
        json.dumps(results, indent=2)
    )
