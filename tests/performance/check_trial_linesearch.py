"""Residual reuse, state ownership and native graph execution for soft search."""

# ruff: noqa: E402
import sys

sys.path[:0] = ["src", "tests/performance"]
import numpy as np
from check_bsr_only import NoCompiler, matrix

from enjade.solver.runtime import SolverSettings
from enjade.model.scene import cloth
from enjade.solver.runtime import Simulation, SimulationCfg


def simulation():
    model = cloth(5, height=0.0005, pinned=True)
    model.contact.capacity = 256
    return Simulation(
        model,
        cfg=SimulationCfg(sweeps=3, solver=SolverSettings(inner=5, residual_forwarding=True, linesearch=True)),
    )


def main():
    sys.meta_path.insert(0, NoCompiler())
    sim = simulation()
    batch = sim.runtime_batches[0]
    owner = sim.solvers[0]
    pcg = owner.pcg
    data = pcg.assembly
    search, owner.linesearch = owner.linesearch, None
    original = owner.finish_outer
    errors = []

    def finish():
        direction = pcg.soft_result.numpy().reshape(-1).astype(float)
        a, _, _ = matrix(pcg)
        rhs = data.rhs.numpy().reshape(-1).astype(float)
        residual = data.residual.numpy().reshape(-1).astype(float)
        exact = float(direction @ a @ direction)
        reused = float(direction @ (rhs - residual))
        errors.append(abs(exact - reused))
        assert abs(exact - reused) <= 2e-5 * max(abs(exact), 1e-10), (exact, reused)
        frozen = [
            owner.integration.trial,
            owner.integration.anchor,
            pcg.history,
            data.residual,
            batch.contact_history.state,
            batch.plane_data.state,
        ]
        saved = [tensor.numpy() for tensor in frozen]
        search()
        for tensor, reference in zip(frozen, saved):
            np.testing.assert_array_equal(tensor.numpy(), reference)
        stats = search.stats.numpy()[0]
        np.testing.assert_array_equal(
            pcg.soft_result.numpy().reshape(-1),
            direction.astype(np.float32) * np.float32(stats[0]),
        )
        assert np.isfinite(stats).all(), stats
        if stats[0]:
            assert stats[2] <= 1e-4 * stats[0] * stats[1], stats
        original()

    owner.finish_outer = finish
    for _ in range(5):
        sim.step()
    sim = simulation()
    search = sim.solvers[0].linesearch
    before = search.stats.numpy()
    run = sim.capture_run()
    np.testing.assert_array_equal(search.stats.numpy(), before)
    run.launch(5)
    result = run.result()
    assert result["completed"] == 5 and result["error"] == 0, result
    assert search.stats.numpy()[0, 5] == 15
    print(
        "soft search: BSR residual reuse, frozen state, single scaling and graph passed",
        max(errors),
    )


if __name__ == "__main__":
    main()
