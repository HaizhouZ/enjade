# ruff: noqa: E402
"""Actual broadphase/DAT test: a large rigid arc hits a thin fixed wall.

The start and end rod configurations both clear the wall. Its intermediate
rotation does not, so testing only endpoint AABBs would miss this obstruction.
"""

import json
from pathlib import Path
import sys

sys.path[:0] = ["src", "tests/body"]
import numpy as np
from check_rigid import box
from vertex_lab.model.model import Model
from vertex_lab.solver.runtime import Simulation
from vertex_lab.solver.dual_state_local_pcg import install_dual_state_local_pcg


def cuboid(halfsize, center, mode):
    body = box(mode, center)
    body.points *= np.array(halfsize) / 0.02
    d = 2 * np.array(halfsize)
    body.inertia = (
        body.mass
        / 12
        * np.diag([d[1] ** 2 + d[2] ** 2, d[0] ** 2 + d[2] ** 2, d[0] ** 2 + d[1] ** 2])
    ).astype(np.float32)
    body.validate()
    return body


def main():
    rod = cuboid([0.12, 0.005, 0.005], [0, 0, 0.3], "kinematic")
    wall = cuboid([0.03, 0.001, 0.03], [0, 0.075, 0.3], "static")
    model = Model.mesh([], bodies=[rod, wall])
    model.contact.capacity = 2048
    sim = Simulation(
        [model], dt=1 / 120, sweeps=20, cache_capacity=16384, gravity=(0, 0, 0)
    )
    install_dual_state_local_pcg(sim, 5, residual_forwarding=True)
    world = sim.worlds[0]
    theta = 0.95 * np.pi
    world.set_body_target(0, [0, 0, 0.3], [np.cos(theta / 2), 0, 0, np.sin(theta / 2)])
    sim.enable_graph()
    sim.step()
    pose = world.body_pose.cpu().numpy()[0]
    accepted_angle = 2 * np.arctan2(abs(pose[6]), abs(pose[3]))
    assert 1e-5 < accepted_angle < theta * 0.9, (accepted_angle, theta)
    # Check the accepted rotation path against the wall's horizontal slab.
    # In this planar example, test the rod rectangle at 501 path samples.
    min_gap = float("inf")
    for angle in np.linspace(0, accepted_angle, 501):
        c, s = np.cos(angle), np.sin(angle)
        rotation = np.array([[c, -s], [s, c]])
        rect = rod.points[:, :2] @ rotation.T
        wall_rect = wall.points[:, :2] + wall.translation[:2]
        axes = [rotation[:, 0], rotation[:, 1], np.array([1, 0]), np.array([0, 1])]
        gaps = []
        for axis in axes:
            a, b = rect @ axis, wall_rect @ axis
            gaps.append(max(b.min() - a.max(), a.min() - b.max()))
        min_gap = min(min_gap, max(gaps))
    assert min_gap >= -2e-7, min_gap
    result = dict(
        status="pass",
        proposed_angle_rad=theta,
        accepted_angle_rad=float(accepted_angle),
        min_separating_gap_m=float(min_gap),
    )
    Path("results/multi-rigid-body-design/rotation-contact.json").write_text(
        json.dumps(result, indent=2)
    )
    print(result)


if __name__ == "__main__":
    main()
