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
)

from moving_plane_dat import make_shift


def run(
    worlds, positions, displacement, pairs, cap_at=None, vertex_bodies=None, curves=None
):
    n, ni, capacity = len(positions), 512, 16
    bodies = 0 if vertex_bodies is None else max(vertex_bodies) + 1
    owner_ids = (
        np.arange(n)
        if vertex_bodies is None
        else np.where(
            np.asarray(vertex_bodies) >= 0, n + np.asarray(vertex_bodies), np.arange(n)
        )
    )
    nf = 3 * n + 2
    ii = np.zeros((worlds, ni), np.int32)
    if bodies:
        ii[:, Field.vertex_body] = 200
        ii[:, 200 : 200 + n] = vertex_bodies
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
    curve = torch.zeros((worlds, n if bodies else 1, 5), device="cuda")
    if curves is not None:
        curve.copy_(torch.tensor(np.tile(curves, (worlds, 1, 1)), device="cuda"))
    geom = torch.zeros((worlds, capacity, 10), device="cuda")
    geom[:, :, 2] = 1
    coefficients = torch.empty((worlds, capacity, 8), device="cuda")
    previous = torch.zeros((worlds, n + bodies), device="cuda")
    next_ = torch.ones_like(previous)
    caps = torch.ones_like(previous)
    if cap_at:
        for vertex, value in cap_at.items():
            caps[:, vertex] = value
    next_.copy_(caps)
    factors = torch.zeros((worlds, n), device="cuda")
    body_factor = torch.ones((worlds, 1), device="cuda")
    status = torch.zeros((worlds, 3), dtype=torch.int32, device="cuda")
    config = dict(worlds=worlds, n=n, bodies=bodies, ni=ni, nf=nf)
    kernels = {p: make_pairs(**config, cap=capacity, prepare=p) for p in (True, False)}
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
    shift = make_shift(**config, cap=capacity)
    cached = torch.empty_like(coefficients, dtype=torch.float64)
    prepare_cached = make_pairs(
        **config, cap=capacity, prepare=True, cached_projection=True
    )
    traces = []
    for iteration in range(2):
        if iteration == 0:
            kernels[True](*pair_args)
            first = next_.clone()
            next_.copy_(caps)
            active_count.zero_()
            prepare_cached(*pair_args[:5], cached, *pair_args[6:])
            assert torch.equal(next_, first), (
                "Fused preparation changed first acceptance"
            )
        else:
            shift(
                integers,
                F,
                cached,
                previous,
                next_,
                caps,
                active,
                active_count,
                factors,
                body_factor,
                status,
            )
        alpha = next_.cpu().numpy().astype(float)
        if traces:
            assert np.all(alpha >= traces[-1])
        coeff = coefficients.cpu().numpy().astype(float)
        normals = geom.cpu().numpy()[:, :, :3].astype(float)
        x64, d64 = (
            np.asarray(positions, dtype=float),
            np.asarray(displacement, dtype=float),
        )
        if iteration:
            expected = plane_oracle(
                x64,
                normals,
                coeff,
                pairs,
                traces[0],
                caps.cpu().numpy(),
                owner_ids,
                float(ff[0, 3 * n]),
            )
            np.testing.assert_allclose(alpha, expected, rtol=3e-7, atol=1e-12)
            assert np.all(alpha <= expected + 1e-12)
            baseline = next_.clone()
            next_.copy_(torch.tensor(traces[0], dtype=torch.float32, device="cuda"))
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                shift(
                    integers,
                    F,
                    cached,
                    previous,
                    next_,
                    caps,
                    active,
                    active_count,
                    factors,
                    body_factor,
                    status,
                )
            for _ in range(3):
                next_.copy_(torch.tensor(traces[0], dtype=torch.float32, device="cuda"))
                graph.replay()
                assert torch.equal(next_, baseline)
        effective = alpha[:, owner_ids]
        for row, pair in enumerate(pairs):
            kind, *ids = pair
            for h in range(3 if kind == 0 else 4):
                a, b = (0, h + 1) if kind == 0 else (h // 2, 2 + h % 2)
                na = normals[:, row]
                true_gap = np.sum(na * (x64[ids[a]] - x64[ids[b]]), axis=1)

                def contribution(v, sign):
                    if bodies and vertex_bodies[v] >= 0:
                        return sign * np.sum(
                            na * curves[v, :3].astype(float), axis=1
                        ) - 0.5 * np.linalg.norm(na, axis=1) * float(curves[v, 3])
                    return sign * np.sum(na * d64[v], axis=1)

                true_ca = contribution(ids[a], 1)
                true_cb = contribution(ids[b], -1)
                assert np.all(coeff[:, row, h] <= true_gap + 1e-15)
                assert np.all(coeff[:, row, 4 + a] <= true_ca + 1e-15)
                assert np.all(coeff[:, row, 4 + b] <= true_cb + 1e-15)
                assert np.all(
                    true_gap
                    + true_ca * effective[:, ids[a]]
                    + true_cb * effective[:, ids[b]]
                    >= -1e-12
                )
                sep = (
                    coeff[:, row, h]
                    + coeff[:, row, 4 + a] * effective[:, ids[a]]
                    + coeff[:, row, 4 + b] * effective[:, ids[b]]
                )
                assert np.all(sep >= -1e-12), (iteration, row, sep)
        traces.append(alpha)
    assert not bool(status.any())
    return traces


def plane_oracle(x, normals, coeff, pairs, baseline, caps, owners, gamma):
    result = caps.astype(float).copy()
    for w in range(len(result)):
        for row, (kind, *ids) in enumerate(pairs):
            ids = np.array(ids)
            z = (x[ids] - x[ids[0]]) @ normals[w, row]
            c = coeff[w, row, 4:]
            base = baseline[w, owners[ids]]
            front = np.arange(4) < (1 if kind == 0 else 2)
            lower = np.min((z + c * base)[front])
            upper = np.max((z - c * base)[~front])
            margin = 0.5 * (1 - gamma) * max(0.0, np.min(z[front]) - np.max(z[~front]))
            needs = np.maximum(-c, 0) * (1 - base)
            a, b = np.max(needs[front]), np.max(needs[~front])
            fraction = b / (a + b) if a + b else 0.5
            plane = upper + margin + fraction * max(0.0, lower - upper - 2 * margin)
            slack = np.where(front, 1.0, -1.0) * (z - plane) + c * base - margin
            for h in range(4):
                if c[h] < 0:
                    bound = min(1.0, base[h] + max(0.0, slack[h]) / (-c[h]))
                    result[w, owners[ids[h]]] = min(result[w, owners[ids[h]]], bound)
    return result


def main():
    summaries = []
    for worlds in (1, 8):
        x = np.array([[0, 0, 0.05], [-1, -1, 0], [1, -1, 0], [0, 1, 0]], np.float32)
        d = np.zeros_like(x)
        d[:, 2] = 1
        pairs = [[0, 0, 1, 2, 3]]
        trace = run(worlds, x, d, pairs)
        np.testing.assert_array_equal(trace[1], 1)
        common = trace[1][0].tolist()
        trace = run(worlds, x, d, pairs, {0: 0.085})
        assert np.all(trace[1][:, 1:] < 0.135)
        third = trace[1][0].tolist()
        x[0, 2], d[0, 2] = 1, -1
        trace = run(worlds, x, d, pairs)
        np.testing.assert_allclose(trace[1], 0.425, atol=2e-8)
        chain = np.zeros((8, 3), np.float32)
        chain[:, 2] = np.arange(8) * 0.05
        dc = np.zeros_like(chain)
        dc[:, 2] = 1
        pairs = [[0, i + 1, i, i, i] for i in range(7)]
        a = run(worlds, chain, dc, pairs, {7: 0})
        b = run(worlds, chain, dc, pairs[::-1], {7: 0})
        np.testing.assert_array_equal(a, b)
        summaries.append(
            dict(
                worlds=worlds,
                common=common,
                third_party=third,
                monotone=True,
                separated=True,
                permutation_bitwise=True,
            )
        )
    rng = np.random.default_rng(4142)
    x = np.array([[0, 0, 0.05], [-1, -1, 0], [1, -1, 0], [0, 1, 0]], np.float32)
    for _ in range(32):
        d = rng.normal(size=x.shape).astype(np.float32)
        run(8, x, d, [[0, 0, 1, 2, 3]], dict(enumerate(rng.uniform(0, 1, 4))))
    x_edge = np.array([[-1, 0, 0.03], [1, 0, 0.03], [0, -1, 0], [0, 1, 0]], np.float32)
    for _ in range(16):
        d = rng.normal(size=x_edge.shape).astype(np.float32)
        run(8, x_edge, d, [[1, 0, 1, 2, 3]], dict(enumerate(rng.uniform(0, 1, 4))))
    # Triangle is one rotating rigid body; coefficients bound its whole arc.
    curves = np.zeros((4, 5), np.float32)
    omega = np.array([0, 0.4, 0], np.float32)
    curves[1:, :3] = np.cross(omega, x[1:])
    curves[1:, 3] = 0.4**2 * np.linalg.norm(x[1:][:, [0, 2]], axis=1)
    d = np.zeros_like(x)
    rigid_trace = run(
        8, x, d, [[0, 0, 1, 2, 3]], vertex_bodies=[-1, 0, 0, 0], curves=curves
    )
    for t in np.linspace(0, 1, 101):
        angle = t * rigid_trace[1][0, 4] * 0.4
        rigid_z = -np.sin(angle) * x[1:, 0] + np.cos(angle) * x[1:, 2]
        assert np.all(float(x[0, 2]) >= rigid_z)
    summaries.append(
        dict(
            random_fixtures=48,
            worlds=8,
            rigid_curve=True,
            oracle=True,
            graph_replays_bitwise=3,
        )
    )
    print(json.dumps(summaries, indent=2))


if __name__ == "__main__":
    main()
