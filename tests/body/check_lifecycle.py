# ruff: noqa: E402
"""Rigid-only setup, capture preservation and reset/reinstallation contracts."""

import json
from pathlib import Path
import sys

sys.path[:0] = ["src", "tests/body"]
import numpy as np
from check_rigid import box
from vertex_lab.model.model import Model
from vertex_lab.solver.runtime import Simulation
from vertex_lab.solver.dual_state_local_pcg import install_dual_state_local_pcg


def main():
    model = Model.mesh([], bodies=[box(), box("kinematic", center=(0.2, 0, 0.5))])
    model.contact.capacity = 256
    sim = Simulation([model], dt=1 / 120, sweeps=3, cache_capacity=4096)
    install_dual_state_local_pcg(sim, 5, residual_forwarding=True)
    w = sim.worlds[0]
    w.set_body_target(1, [0.2, 0.01, 0.5], [1, 0, 0, 0])
    before = w.body_snapshot()
    sim.enable_graph()
    for k, value in before.items():
        np.testing.assert_array_equal(w.body_snapshot()[k], value)
    sim.step()
    expected_q, expected_pose = w.args[2].clone(), w.body_pose.clone()
    np.testing.assert_allclose(w.body_pose[0, 2].item(), 0.5 - 9.81 / 120**2, atol=1e-7)
    sim.reset()
    install_dual_state_local_pcg(sim, 5, residual_forwarding=True)
    w = sim.worlds[0]
    w.set_body_target(1, [0.2, 0.01, 0.5], [1, 0, 0, 0])
    sim.enable_graph()
    sim.step()
    np.testing.assert_array_equal(w.args[2].numpy(), expected_q.numpy())
    np.testing.assert_array_equal(w.body_pose.numpy(), expected_pose.numpy())
    result = dict(
        status="pass", rigid_only=True, capture_preserves_state=True, reset_bitwise=True
    )
    Path("results/multi-rigid-body-design/lifecycle.json").write_text(
        json.dumps(result, indent=2)
    )
    print(result)


if __name__ == "__main__":
    main()
