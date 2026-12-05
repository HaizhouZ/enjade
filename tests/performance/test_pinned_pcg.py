"""Check live pinning against explicit elimination, including stale RF directions."""
import numpy as np

from solver_helpers import matrix, reference
from enjade.common.fields import Field
from enjade.model.scene import cloth
from enjade.solver.runtime import Simulation, SimulationCfg, SolverSettings


def check(modes):
    model = cloth(11, pinned=False, ground=False)
    sim = Simulation(model, cfg=SimulationCfg(
        sweeps=5, solver=SolverSettings(inner=10, coarse_modes=modes, residual_forwarding=True)
    ))
    w = sim.world
    pcg = sim._solvers[0].pcg
    solve = pcg.solve
    pins = [59, 60, 61]
    locked = np.repeat(np.isin(np.arange(121), pins), 3)
    flags = [w.integers[w.header[Field.particle_flags] + j] for j in pins]
    old = [v.numpy().copy() for v in flags]
    sim.step()
    for j, flag, value in zip(pins, flags, old):
        flag.copy_(np.asarray(int(value) & ~1, np.int32))
        w.target[j].copy_(w.positions()[j] + np.array([0, 0, .001], np.float32))

    calls = []
    def probe():
        A, M, free = matrix(pcg, raw=True)
        np.testing.assert_array_equal(~free, locked)
        assert not A[locked].any() and not A[:, locked].any()
        b = pcg.assembly.rhs.numpy().astype(float)
        assert not b[locked].any()
        history = pcg.history.numpy().reshape(-1)
        history[locked] = 10
        pcg.history.copy_(history.reshape(pcg.history.shape))
        solve()
        x = pcg.soft_result.numpy().ravel()
        assert not x[locked].any() and not pcg.history.numpy().ravel()[locked].any()
        if not modes and not calls:
            ix = np.ix_(free, free)
            expected, _ = reference(A[ix], M[ix], b[free], history[free].astype(float), 9, False)
            np.testing.assert_allclose(x[free], expected, atol=2e-7, rtol=2e-4)
        calls.append(1)

    pcg.solve = probe
    sim.step()
    assert len(calls) == 5
    pcg.solve = solve
    for flag, value in zip(flags, old):
        flag.copy_(value)
    sim.step()
    A, _, free = matrix(pcg, raw=True)
    assert free.all() and A[locked][:, ~locked].any()


def test_pinned_pcg():
    for modes in (0, 7):
        check(modes)
