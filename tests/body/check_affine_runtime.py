"""Production affine integration through the solver, contact, BSR and PCG."""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from check_rigid import make_scene

from enjade.solver.runtime import Simulation, SolverSettings, SimulationCfg


def main():
    model = make_scene().worlds[0].model
    sim = Simulation(
        model, cfg=SimulationCfg(dt=1 / 120, sweeps=5, solver=SolverSettings(
            inner=10, residual_forwarding=True, affine_bodies=True, linesearch=True
        )),
    cache_capacity=4096,
        )
    owner = sim.solvers[0]
    body, pcg = owner.rigid_data, owner.pcg
    initial = body.committed.numpy().copy()
    sim.enable_graph()
    for _ in range(120):
        sim.step()
    q = body.committed.numpy()[0]
    A = q[:, 3:].reshape(-1, 3, 3).transpose(0, 2, 1)
    strain = np.linalg.norm(A.transpose(0, 2, 1) @ A - np.eye(3), axis=(1, 2))
    assert not pcg.assembly.diagnostic.numpy().any(), pcg.assembly.diagnostic.numpy()
    assert not sim.runtime_batches[0].integration.status.numpy()[0, 2]
    np.testing.assert_array_equal(q[1:], initial[0, 1:])
    assert strain[0] < 1e-4, strain
    expected_drop = -9.81 * (1 / 120) ** 2 * 120 * 121 / 2
    drop = q[0, 2] - initial[0, 0, 2]
    np.testing.assert_allclose(drop, expected_drop, atol=2e-4, rtol=2e-5)
    report = dict(
        frames=120, outer=5, pcg=10, graph_replay=True,
        actual_runtime_classes=True, soft_vertices=pcg.assembly.soft,
        bodies=pcg.assembly.bodies, solver_dofs=pcg.nodes * 3,
        maximum_strain=float(max(strain)), drop=float(drop),
        expected_drop=float(expected_drop), controller_dat_integrated=True,
        line_search=True, line_search_stats=owner.linesearch.stats.numpy().tolist(),
    )
    Path("build/abd-complete/runtime.json").write_text(json.dumps(report, indent=2) + "\n")
    print(report)


if __name__ == "__main__":
    main()
