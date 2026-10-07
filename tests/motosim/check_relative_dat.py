# ruff: noqa: E402
"""GPU contracts for synchronous, opposing and third-party limited motion."""

import json
import sys
import numpy as np
import torch

sys.path.insert(0, "src")
from vertex_lab.fields import Field
from vertex_lab.retained_dat.tile_relative_accept import (
    make_pairs,
    make_vectors,
    make_relax,
)


def run(worlds, positions, displacement, pairs, cap_at=None):
    n, ni, capacity = len(positions), 512, 16
    nf = 3 * n + 2
    ii = np.zeros((worlds, ni), np.int32)
    ii[:, Field.reference] = 0
    ii[:, Field.dat_gamma] = 3 * n
    ii[:, Field.length_scale] = 3 * n + 1
    ii[:, Field.candidate_count] = len(pairs)
    ii[:, Field.dat_candidates] = 256
    ii[:, 256 : 256 + 5 * len(pairs)] = np.asarray(pairs).reshape(-1)
    ff = np.zeros((worlds, nf), np.float32)
    ff[:, : 3 * n] = np.asarray(positions).reshape(-1)
    ff[:, 3 * n] = 0.85
    ff[:, 3 * n + 1] = 1
    integers = torch.tensor(ii, device="cuda")
    F = torch.tensor(ff, device="cuda")
    D = torch.tensor(
        np.tile(displacement, (worlds, 1, 1)), dtype=torch.float32, device="cuda"
    )
    curve = torch.zeros((worlds, 1, 5), device="cuda")
    geom = torch.zeros((worlds, capacity, 10), device="cuda")
    geom[:, :, 2] = 1
    coefficients = torch.empty((worlds, capacity, 8), device="cuda")
    previous = torch.zeros((worlds, n), device="cuda")
    next_ = torch.ones_like(previous)
    caps = torch.ones_like(previous)
    if cap_at:
        for vertex, value in cap_at.items():
            caps[:, vertex] = value
    next_.copy_(caps)
    factors = torch.zeros_like(previous)
    body_factor = torch.ones((worlds, 1), device="cuda")
    table = torch.zeros((worlds, 1, 22), device="cuda")
    status = torch.zeros((worlds, 3), dtype=torch.int32, device="cuda")
    config = dict(worlds=worlds, n=n, bodies=0, ni=ni, nf=nf)
    kernels = {p: make_pairs(**config, cap=capacity, prepare=p) for p in (True, False)}
    reset = make_vectors(**config, planes=0, mode="reset")
    active = torch.empty((worlds, capacity), dtype=torch.int32, device="cuda")
    active_count = torch.zeros(worlds, dtype=torch.int32, device="cuda")
    pair_args = (
        integers,
        F,
        D,
        curve,
        geom,
        coefficients,
        previous,
        next_,
        status,
        active,
        active_count,
    )
    vector_args = (
        integers,
        F,
        D,
        curve,
        table,
        previous,
        next_,
        caps,
        factors,
        body_factor,
        active_count,
    )
    fused = make_relax(**config, cap=capacity)
    fused_previous = torch.empty_like(previous)
    fused_next = torch.empty_like(next_)
    first_alpha = None
    traces = []
    for iteration in range(8):
        if iteration:
            reset(*vector_args)
        kernels[iteration == 0](*pair_args)
        if iteration == 0:
            first_alpha = next_.clone()
        fused_next.copy_(first_alpha)
        fused_previous.zero_()
        fused(
            integers,
            F,
            coefficients,
            fused_previous,
            fused_next,
            caps,
            active,
            active_count,
            factors,
            body_factor,
            iteration + 1,
        )
        assert torch.equal(fused_next, next_), "Fused pass changed the acceptance"
        alpha = next_.cpu().numpy().astype(float)
        if traces:
            assert np.all(alpha >= traces[-1])
        coeff = coefficients.cpu().numpy().astype(float)
        normals = geom.cpu().numpy()[:, :, :3].astype(float)
        x64, d64 = (
            np.asarray(positions, dtype=float),
            np.asarray(displacement, dtype=float),
        )
        for row, pair in enumerate(pairs):
            kind, *ids = pair
            for h in range(3 if kind == 0 else 4):
                a, b = (0, h + 1) if kind == 0 else (h // 2, 2 + h % 2)
                na = normals[:, row]
                true_gap = np.sum(na * (x64[ids[a]] - x64[ids[b]]), axis=1)
                true_ca = np.sum(na * d64[ids[a]], axis=1)
                true_cb = -np.sum(na * d64[ids[b]], axis=1)
                assert np.all(coeff[:, row, h] <= true_gap + 1e-15)
                assert np.all(coeff[:, row, 4 + a] <= true_ca + 1e-15)
                assert np.all(coeff[:, row, 4 + b] <= true_cb + 1e-15)
                assert np.all(
                    true_gap + true_ca * alpha[:, ids[a]] + true_cb * alpha[:, ids[b]]
                    >= -1e-12
                )
                sep = (
                    coeff[:, row, h]
                    + coeff[:, row, 4 + a] * alpha[:, ids[a]]
                    + coeff[:, row, 4 + b] * alpha[:, ids[b]]
                )
                assert np.all(sep >= -1e-12), (iteration, row, sep)
        traces.append(alpha)
    assert not bool(status.any())
    return traces


def check_rounding():
    """Directed arithmetic never exceeds the FP64 constraint bound."""
    rng = np.random.default_rng(5123)
    worlds, n, capacity, ni, nf = 8, 128, 256, 2048, 2
    ids = rng.integers(0, n, size=(capacity, 4), dtype=np.int32)
    ii = np.zeros((worlds, ni), np.int32)
    ii[:, Field.dat_candidates] = 256
    ii[:, Field.dat_gamma] = 0
    ii[:, Field.length_scale] = 1
    ii[:, Field.candidate_count] = capacity
    ii[:, 256 : 256 + 5 * capacity] = np.column_stack(
        (np.ones(capacity, np.int32), ids)
    ).reshape(-1)
    f = np.tile(np.array([0.85, 1], np.float32), (worlds, 1))
    coeff = np.empty((worlds, capacity, 8), np.float32)
    coeff[:, :, :4] = 10 ** rng.uniform(-9, 1, (worlds, capacity, 4))
    coeff[:, :, 4:] = (10 ** rng.uniform(-6, 3, (worlds, capacity, 4))) * rng.choice(
        [-1, 1], (worlds, capacity, 4)
    )
    i, ff, cc = [torch.tensor(x, device="cuda") for x in (ii, f, coeff)]
    old = torch.zeros((worlds, n), device="cuda")
    nxt = torch.ones_like(old)
    active = torch.arange(capacity, dtype=torch.int32, device="cuda").repeat(worlds, 1)
    count = torch.full((worlds,), capacity, dtype=torch.int32, device="cuda")
    zero = torch.zeros((worlds, n, 3), device="cuda")
    curve = torch.zeros((worlds, 1, 5), device="cuda")
    geom = torch.zeros((worlds, capacity, 10), device="cuda")
    status = torch.zeros((worlds, 3), dtype=torch.int32, device="cuda")
    kernel = make_pairs(
        worlds=worlds, n=n, bodies=0, ni=ni, nf=nf, cap=capacity, prepare=False
    )
    max_error = 0.0
    for _ in range(6):
        before = old.cpu().numpy().astype(float)
        oracle = np.ones_like(before)
        for h in range(4):
            a, b = h // 2, 2 + h % 2
            ca, cb = coeff[:, :, 4 + a].astype(float), coeff[:, :, 4 + b].astype(float)
            closing = np.maximum(-ca, 0) + np.maximum(-cb, 0)
            bound = np.minimum(
                1,
                (
                    float(f[0, 0]) * coeff[:, :, h].astype(float)
                    + np.maximum(ca, 0) * before[:, ids[:, a]]
                    + np.maximum(cb, 0) * before[:, ids[:, b]]
                )
                / np.maximum(closing, 1e-300),
            )
            for w in range(worlds):
                np.minimum.at(oracle[w], ids[ca[w] < 0, a], bound[w, ca[w] < 0])
                np.minimum.at(oracle[w], ids[cb[w] < 0, b], bound[w, cb[w] < 0])
        kernel(i, ff, zero, curve, geom, cc, old, nxt, status, active, count)
        actual = nxt.cpu().numpy().astype(float)
        assert np.all(actual <= oracle + 1e-15)
        assert np.all(actual >= before)
        max_error = max(max_error, float(np.max(oracle - actual)))
        np.testing.assert_allclose(actual, oracle, rtol=5e-7, atol=1e-15)
        old.copy_(nxt)
        nxt.fill_(1)
    return dict(
        worlds=worlds,
        constraints=worlds * capacity * 4,
        passes=6,
        conservative=True,
        max_acceptance_error=max_error,
    )


def main():
    summaries = [check_rounding()]
    for worlds in (1, 8):
        x = np.array([[0, 0, 0.05], [-1, -1, 0], [1, -1, 0], [0, 1, 0]], np.float32)
        d = np.zeros_like(x)
        d[:, 2] = 1
        pairs = [[0, 0, 1, 2, 3]]
        trace = run(worlds, x, d, pairs)
        np.testing.assert_array_equal(trace[1], 1)
        common = trace[1][0].tolist()
        trace = run(worlds, x, d, pairs, {0: 0.085})
        np.testing.assert_allclose(trace[1][:, 1:], 0.085 + 0.85 * (0.05 - 8e-7), atol=2e-8)
        third_party = trace[1][0].tolist()
        x[0, 2], d[0, 2] = 1, -1
        trace = run(worlds, x, d, pairs)
        np.testing.assert_allclose(trace[0], 0.85 * (1.0 - 8e-7) / 2, atol=2e-8)
        opposing = trace[0][0].tolist()
        chain = np.zeros((8, 3), np.float32)
        chain[:, 2] = np.arange(8) * 0.05
        dc = np.zeros_like(chain)
        dc[:, 2] = 1
        constraints = [[0, i + 1, i, i, i] for i in range(7)]
        a = run(worlds, chain, dc, constraints, {7: 0})
        b = run(worlds, chain, dc, constraints[::-1], {7: 0})
        np.testing.assert_array_equal(a, b)
        summaries.append(
            dict(
                worlds=worlds,
                common_motion=common,
                third_party_limit=third_party,
                opposing_motion=opposing,
                every_pass_feasible=True,
                monotone=True,
                permutation_bitwise=True,
            )
        )
    print(json.dumps(summaries, indent=2))


if __name__ == "__main__":
    main()
