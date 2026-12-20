"""Packed reductions must agree with the general cooperative grid."""

import numpy as np
import pytest

from solver_helpers import box

from enjade.common import runtime as gpu
from enjade.model.scene import cloth
from enjade.solver.runtime import Simulation, SimulationCfg, SolverSettings


@pytest.mark.parametrize("edge", [8, 10])
@pytest.mark.parametrize("adaptive", [False, True])
@pytest.mark.parametrize("mixed", [False, True])
def test_packed_solve(edge, adaptive, mixed):
    model = cloth(edge, pinned=True, ground=False)
    if mixed:
        model = model.with_bodies([box(center=(.2, .2, .3))])
    model.contact.self_contact = False
    sim = Simulation(model, cfg=SimulationCfg(dt=1/300, sweeps=5, solver=SolverSettings(inner=10, affine_bodies=mixed)))
    rng = np.random.default_rng(724)
    sim.worlds[0].force[:edge * edge].copy_(gpu.tensor(rng.normal(size=(edge * edge, 3)).astype(np.float32)))
    sim.step()
    pcg = sim._solvers[0].pcg
    a = pcg.assembly
    assert a.body_dofs == (12 if mixed else 6)
    counters = gpu.zeros(3, dtype=gpu.int32)
    if adaptive:
        pcg.configure_exit(1e-4, counters)
    if not pcg._packed_cache:
        pytest.skip("This device uses the cooperative grid")
    initial = pcg.history.numpy().copy()

    def solve():
        pcg.history.copy_(gpu.tensor(initial))
        counters.zero_()
        pcg.solve()
        assert not a.diagnostic.numpy().any()
        return [x.numpy() for x in (a.solution, a.residual, pcg.history, counters)]

    result = solve()
    pcg._packed_cache = 0
    pcg._submit_solve = None
    for x, y in zip(result, solve(), strict=True):
        np.testing.assert_array_equal(x, y)


def test_packing_depends_on_support_not_batch():
    from enjade.solver.data import AssemblyData
    from enjade.solver.pcg_step import _mesh_launch

    n = 120
    data = AssemblyData(soft=n, solver_soft=n, geometry_n=n, support_bound=4*n)
    data.rhs = gpu.zeros(n*3)
    data.residual = gpu.zeros((n, 3, 1))
    blocks, _, packed = _mesh_launch(data, n, 1)
    assert blocks == 2
    assert _mesh_launch(data, n, 128)[2] == packed
    data.support_bound = n*n
    assert _mesh_launch(data, n, 1)[2] == 0
    assert _mesh_launch(data, n, 128)[2] == 0
