"""The conditional outer graph preserves parallel mixed-material forks."""

# ruff: noqa: E402
import sys

sys.path[:0] = ["src", "scripts"]
import numpy as np
from grasp_input import load_input
from vertex_lab.solver.runtime import Simulation
from vertex_lab.solver.dual_state_local_pcg import install_dual_state_local_pcg

outputs = []
for gated in (False, True):
    model, _, _ = load_input()
    s = Simulation(
        [model], dt=1 / 120, sweeps=3, gravity=(0, 0, -9.81 * model.units_per_meter)
    )
    install_dual_state_local_pcg(
        s,
        5,
        residual_forwarding=True,
        **(dict(outer_atol=0, outer_torque_atol=0, outer_gap_atol=0) if gated else {}),
    )
    s.enable_graph()
    for _ in range(2):
        s.step()
    outputs.append(s.worlds[0].positions())
    print(
        "mixed", gated, len(s.runtime_batches[0].compact_local.local_names), flush=True
    )
np.testing.assert_array_equal(*outputs)
print("PASS mixed cloth/tet conditional graph equals fixed budget")
