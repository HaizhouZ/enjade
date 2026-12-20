"""Exact elimination of cyclic motion constraints in the analytic final LP."""

import numpy as np

from enjade.common import runtime as gpu
from enjade.contact.dat_joint import bind_program
from enjade.solver._hybrid_dat.analytic import _bind_folded, fold_modes


def test_folded_objective_and_retry():
    # x0 = x6, x0 + 0.75*x1 <= 1. With unit weights, tying the two
    # variables must double the reward of moving x6. Without that weight
    # the solver would prefer x1, yielding a different primal solution.
    coeff = np.zeros((14, 3), np.float64)
    coeff[0] = (1, -1, 1)
    coeff[6] = (-1, 1, 0)
    coeff[1, 2] = 0.75
    owners = gpu.zeros(6, dtype="int32")
    values = gpu.tensor(coeff.ravel())
    rhs = gpu.tensor(np.array([0., 0., 1.]))
    count = gpu.tensor(np.array([3], np.int32))
    cost = gpu.tensor(np.ones(23, np.float32))
    cost[7:16].zero_()
    status = gpu.zeros(3, dtype="int32")
    ties = gpu.tensor(np.array([1], np.int32))
    x = gpu.zeros(7)
    # Force a feasible solution of a different problem into the certificate.
    # The original row check must trigger a full solve on this replay only.
    test_input = gpu.empty_like(values)
    expected = np.array([1, 0, 1, 1, 1, 1, 1], np.float32)

    def bind(fn, *args, **kw):
        if fn is fold_modes:
            args = args[0], test_input, *args[2:]
        return bind_program(fn, *args, **kw)

    graph, solve, cold = _bind_folded(owners, values, rhs, count, cost, x, status, 8e-7, bind, ties)
    for fault in (0, 1, 0):
        if fault:
            test_input.zero_()
        else:
            test_input.copy_(values)
        cold.admission_state.fill_(-1)
        solve()
        assert not status.numpy().any()
        assert not graph.stats.numpy()[0]
        np.testing.assert_array_equal(x.numpy(), expected)
        assert bool(cold.admission_state.numpy()[0] != -1) == bool(fault)
