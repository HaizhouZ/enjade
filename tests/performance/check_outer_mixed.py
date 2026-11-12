"""The conditional outer graph matches the fixed BSR+PCG budget."""

# ruff: noqa: E402
import sys

sys.path[:0] = ["src", "examples"]
import numpy as np
from franka_cloth import build

from vertex_lab.solver.runtime import SolverSettings
from vertex_lab.solver.runtime import Simulation

outputs = []
for gated in (False, True):
    model, _ = build(9, normal_form="al")
    s = Simulation(
        [model], dt=1 / 120, sweeps=3, gravity=(0, 0, -9.81 * model.units_per_meter)
    )
    s.install_pcg(SolverSettings(
        inner=5, residual_forwarding=True,
        outer_atol=0 if gated else None,
        outer_torque_atol=0 if gated else 1e-5,
        outer_gap_atol=0 if gated else 1e-5,
    ))
    s.enable_graph()
    for _ in range(2):
        s.step()
    outputs.append(s.worlds[0].positions())
    print("mixed", gated, s.worlds[0].n, flush=True)
np.testing.assert_array_equal(*outputs)
print("PASS mixed cloth/rigid conditional graph equals fixed budget")
