"""The Hybrid DAT row scatter must preserve inequalities across divergent warp tiles."""

import numpy as np
import pytest

from enjade.backend import runtime as gpu
from enjade.solver.hybrid_dat.dat_rows import bind_admission


@pytest.mark.parametrize("limited", [False, True])
def test_spatial_component_row_scatter(limited: bool):
    from enjade.core.budget import MeshBudget

    budget = MeshBudget(1, 128, 1) if limited else None
    # Four disjoint seven-column components, with varying numbers of active
    # coefficients per row. Row 65 follows two full tiles in the first warp.
    m, n = 5800, 28
    row = np.arange(m)
    group = row // (m // 4)
    length = np.full(m, 7)
    # The second tile diverges during column remapping. The third must still
    # elect a single writer for the shared cursor to keep the tightest row.
    length[36:40] = 5

    a = (np.arange(14)[:, None] < length).astype(np.float64)
    rhs = length * 0.98
    rhs[:: m // 4] = 5.5
    rhs[65] = 3.0
    bases = np.repeat(7 * group, 2).astype(np.int32)
    cost = np.ones(2 * n + 9, np.float32)
    cost[n : n + 9] = 0
    status = gpu.zeros(3, dtype="int32")
    x = gpu.zeros(n)
    data = [
        gpu.tensor(v) for v in (bases, a.ravel(), rhs, np.array([m], np.int32), cost)
    ]
    device, solve = bind_admission(
        data[0], data[1], data[2], data[3], data[4], x, status, 8e-7, budget=budget
    )
    solve()
    assert not status.numpy().any(), device.stats.numpy()
    solution = x.numpy(expected=np.float32).reshape(4, 7)
    np.testing.assert_allclose(
        solution.sum(1), [3.0, 5.5, 5.5, 5.5], atol=1.0e-6, rtol=0
    )
    assert np.max((solution[group] * a[:7].T).sum(1) - rhs) <= 8e-7


def test_direct_chain_replay():
    # A single released variable uncovers the next inequality. Exercise
    # certification, one expansion and full fallback in the same graph.
    n, m = 4100, 64
    coeff = np.zeros((14, m), np.float64)
    bounds = np.full(m, 4.0)
    caps = np.ones(2 * n + 9, np.float32)
    caps[:n] = 2
    caps[n : n + 9] = 0
    status = gpu.zeros(3, dtype="int32")
    x = gpu.zeros(n)
    data = [
        gpu.tensor(v)
        for v in (
            np.zeros(2 * m, np.int32),
            coeff.ravel(),
            bounds,
            np.array([m], np.int32),
            caps,
        )
    ]
    graph, solve = bind_admission(
        data[0], data[1], data[2], data[3], data[4], x, status, 8e-7
    )
    for k in [1, 2, 4, 0, 2]:
        coeff.fill(0)
        bounds.fill(4)
        for j in range(k):
            coeff[j, j] = 1
            if j:
                coeff[j - 1, j] = -1
            bounds[j] = 0 if j else 0.5
        data[1].copy_(coeff.ravel())
        data[2].copy_(bounds)
        solve()
        assert not status.numpy().any()
        expected = np.full(n, 2, np.float32)
        expected[:k] = 0.5
        np.testing.assert_array_equal(x.numpy(), expected)
    assert graph.stats.numpy()[3] == 5
    assert graph.direct_counts.numpy()[2:4].tolist() == [3, 1]

    # Skip both branches on an empty frame, then reuse the same capture.
    data[3].copy_(np.array([0], np.int32))
    solve()
    assert not status.numpy().any()
    np.testing.assert_array_equal(x.numpy(), caps[:n])
    assert graph.stats.numpy()[3] == 5
    data[3].copy_(np.array([m], np.int32))
    solve()
    assert not status.numpy().any()
    np.testing.assert_array_equal(x.numpy(), expected)
    assert graph.stats.numpy()[3] == 6


def test_direct_disconnected_components():
    # More columns than the local basis, sparse noncontiguous rows. Every
    # component has seven independent upper bounds.
    n, m = 7 * 12, 1025
    owners = np.zeros((m, 2), np.int32)
    coeff = np.zeros((14, m), np.float64)
    bounds = np.full(m, 5.0)
    upper = np.linspace(0.6, 1.7, n).astype(np.float32)
    active = (np.arange(n) * 137) % m
    owners[active, :] = ((np.arange(n) // 7) * 7)[:, None]
    coeff[np.arange(n) % 7, active] = 1
    bounds[active] = upper / 2
    packed = np.r_[upper, np.zeros(9, np.float32), np.ones(n, np.float32)]
    status = gpu.zeros(3, dtype="int32")
    x = gpu.zeros(n)
    data = [
        gpu.tensor(v)
        for v in (
            owners.ravel(),
            coeff.ravel(),
            bounds,
            np.array([m], np.int32),
            packed,
        )
    ]
    graph, solve = bind_admission(
        data[0], data[1], data[2], data[3], data[4], x, status, 8e-7
    )
    solve()
    assert not status.numpy().any()
    np.testing.assert_array_equal(x.numpy(), upper / 2)
    assert graph.stats.numpy()[3] == 1
    assert graph.direct_counts.numpy()[1] == 1


def test_admission_scratch_switch():
    # The unique optimum on an odd cycle is x_i = b/2. The same capture
    # alternates working-set, full and direct paths on a recycled matrix.
    _solve_cycle(301, 180000, [(5000, 1.0), (180000, 0.75), (1200, 1.25), (5000, 1.5)])


def test_small_admission_graph():
    # The small-only route skips both the working set and the direct loop.
    _solve_cycle(35, 40, [(35, 1.0), (40, 0.75), (36, 1.25), (39, 1.5)])


def _solve_cycle(n: int, capacity: int, cases: list[tuple[int, float]]) -> None:
    status = gpu.zeros(3, dtype="int32")
    x = gpu.zeros(n)
    owners = gpu.empty(2 * capacity, dtype="int32")
    values = gpu.empty(14 * capacity, dtype="float64")
    rhs = gpu.empty(capacity, dtype="float64")
    live = gpu.zeros(1, dtype="int32")
    caps = gpu.tensor(np.r_[np.ones(n), np.zeros(9), np.ones(n)].astype(np.float32))
    g, solve = bind_admission(owners, values, rhs, live, caps, x, status, 8e-7)
    outer = gpu.Graph()
    outer.capture(solve)
    assert not g.ready
    for case, (m, b) in enumerate(cases):
        p = np.arange(n)
        q = (p + 1) % n
        r = np.arange(m - n, m)
        bases = np.zeros((m, 2), np.int32)
        bases[r, 0], bases[r, 1] = p // 7 * 7, q // 7 * 7
        a = np.zeros((14, m), np.float64)
        a[p % 7, r] = a[7 + q % 7, r] = 1
        v = np.full(m, 3.0)
        v[r] = b
        owners[: 2 * m].copy_(bases.ravel())
        values[: 14 * m].copy_(a.ravel())
        rhs[:m].copy_(v)
        live.copy_(np.array([m], np.int32))
        if case % 2:
            solve()
        else:
            outer.replay()
        assert g.ready == (case >= 1)
        assert not status.numpy().any()
        np.testing.assert_array_equal(x.numpy(), np.full(n, b / 2, np.float32))


@pytest.mark.parametrize("capacity", [257, 1025])
def test_ordered_rigid_pricing_boundary(capacity: int, monkeypatch: pytest.MonkeyPatch):
    # The odd cycle has a unique optimum. Duplicate its edges so every
    # retained row is live, including both sides of the single-CTA cutoff.
    from unittest.mock import Mock

    from enjade.backend.aot.dispatch import solver_kernels
    from enjade.solver.hybrid_dat import dat_rows
    from enjade.solver.hybrid_dat.simplex.spec import Width

    n = 29
    status = gpu.zeros(3, dtype="int32")
    x = gpu.zeros(n)
    live = gpu.zeros(1, dtype="int32")
    caps = gpu.tensor(np.r_[np.ones(n), np.zeros(9), np.ones(n)].astype(np.float32))
    p = np.arange(capacity) % n
    q = (p + 1) % n
    owners = gpu.tensor(np.stack([p // 7, q // 7], axis=1).astype(np.int32).ravel() * 7)
    values = gpu.empty(14 * capacity, dtype="float64")
    rhs = gpu.empty(capacity, dtype="float64")
    bound = Mock(wraps=dat_rows.RowLaunch)
    monkeypatch.setattr(dat_rows, "RowLaunch", bound)
    admission, solve = bind_admission(
        owners,
        values,
        rhs,
        live,
        caps,
        x,
        status,
        8e-7,
        ordered_rigid=True,
    )
    price_rigid = solver_kernels().hybrid_dat.simplex.kernel.price_rigid
    assert sum(call.args[0] is price_rigid for call in bound.call_args_list) == 1
    graph = gpu.Graph()
    with gpu.concurrent_worlds():
        graph.capture(solve)
    # A larger reserve must still select compact pricing on small frames.
    # Cross the Direct threshold and return to the small full solver.
    cases = [(2 * Width, 1.0), (2 * Width + 1, 0.75)]
    if capacity > 1024:
        cases.extend([(1024, 1.0), (1025, 1.5)])
    for m, bound in [*cases, (n, 1.25), (capacity, 1.5)]:
        before = admission.direct_counts.numpy().copy()
        a = np.zeros((14, m), np.float64)
        a[p[:m] % 7, np.arange(m)] = a[7 + q[:m] % 7, np.arange(m)] = 1
        values[: 14 * m].copy_(a.ravel())
        rhs[:m].copy_(np.full(m, bound))
        live.copy_(np.array([m], np.int32))
        graph.replay()
        assert not status.numpy().any(), admission.stats.numpy()
        assert bool((admission.direct_counts.numpy() != before).any()) == (m > 1024)
        np.testing.assert_array_equal(x.numpy(), np.full(n, bound / 2, np.float32))
