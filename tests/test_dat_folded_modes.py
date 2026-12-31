"""Exact elimination of cyclic motion constraints in the analytic final LP."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

import cutlass
import numpy as np

from enjade.backend import runtime as gpu
from enjade.backend.aot.dispatch import solver_kernels
from enjade.solver.hybrid_dat.analytic import bind_folded
from enjade.solver.hybrid_dat.dat_joint import RowLaunch

if TYPE_CHECKING:
    from pytest import MonkeyPatch


def test_folded_objective_and_retry(monkeypatch: MonkeyPatch):
    # x0 = x6, x0 + 0.75*x1 <= 1. With unit weights, tying the two
    # variables must double the reward of moving x6. Without that weight
    # the solver would prefer x1, yielding a different primal solution.
    coeff = np.zeros((14, 3), np.float64)
    coeff[0] = (1, -1, 1)
    coeff[6] = (-1, 1, 0)
    coeff[1, 2] = 0.75
    owners = gpu.zeros(6, dtype="int32")
    values = gpu.tensor(coeff.ravel())
    rhs = gpu.tensor(np.array([0.0, 0.0, 1.0]))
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

    def bind(
        fn: Callable[..., None],
        *args: gpu.Tensor | cutlass.Numeric,
        blocks: int | cutlass.Int32 | None,
    ) -> RowLaunch:
        if fn is solver_kernels().hybrid_dat.admission.kernel.fold_modes:
            args = args[0], test_input, *args[2:]
        return RowLaunch(fn, *args, blocks=blocks)

    monkeypatch.setattr("enjade.solver.hybrid_dat.analytic.RowLaunch", bind)
    graph, solve, cold = bind_folded(
        owners, values, rhs, count, cost, x, status, 8e-7, ties
    )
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
