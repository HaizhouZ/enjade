# ruff: noqa: E402
"""GPU contracts for synchronous, opposing and third-party limited motion."""

import json
import sys

import numpy as np

from vertex_lab.common import runtime as rt

sys.path.insert(0, "src")
from dat_fixture import propagation

from cutlass import cute
import cuda.bindings.driver as cuda
from vertex_lab.aot.dispatch import programs
from vertex_lab.common.fields import Field


def run(worlds, positions, displacement, pairs, cap_at=None, thickness=None):
    n, ni, capacity = len(positions), 512, 16
    nf = 4 * n + 3
    ii = np.zeros((worlds, ni), np.int32)
    ii[:, Field.collision_thickness] = 3 * n + 2
    ii[:, Field.reference] = 0
    ii[:, Field.dat_gamma] = 3 * n
    ii[:, Field.length_scale] = 3 * n + 1
    ii[:, Field.vertex_count] = n
    ii[:, Field.soft_vertex_count] = n
    ii[:, Field.surface_tri_indices] = 128
    ii[:, Field.surface_edge_indices] = 160
    ii[:, Field.dat_eps] = 4 * n + 2
    ii[:, Field.candidate_count] = len(pairs)
    ii[:, Field.dat_candidates] = 256
    ii[:, 256 : 256 + 5 * len(pairs)] = np.asarray(pairs).reshape(-1)
    ff = np.zeros((worlds, nf), np.float32)
    ff[:, : 3 * n] = np.asarray(positions).reshape(-1)
    ff[:, 3 * n] = 0.85
    ff[:, 3 * n + 1] = 1
    radii = np.zeros(n, np.float32) if thickness is None else np.asarray(thickness, np.float32)
    ff[:, 3*n+2:4*n+2] = radii
    ff[:, 4*n+2] = 1e-6
    triangle_index = 0
    edge_index = 0
    queue_items = []
    for kind, a, b, c, d in pairs:
        if kind == 0:
            ii[:, 128 + 3 * triangle_index:131 + 3 * triangle_index] = (b, c, d)
            queue_items.append((kind, a, triangle_index))
            triangle_index += 1
        else:
            ii[:, 160 + 4 * edge_index:168 + 4 * edge_index] = (-1, -1, a, b, -1, -1, c, d)
            queue_items.append((kind, edge_index, edge_index + 1))
            edge_index += 2
    integers = rt.tensor(ii, device="cuda")
    F = rt.tensor(ff, device="cuda")
    D = rt.tensor(
        np.tile(displacement, (worlds, 1, 1)), dtype=rt.float32, device="cuda"
    )
    curve = rt.zeros((worlds, 1, 5), device="cuda")
    geom = rt.zeros((worlds, capacity, 10), device="cuda")
    geom[:, :, 2] = 1
    coefficients = rt.empty((worlds, capacity, 8), device="cuda")
    previous = rt.zeros((worlds, n), device="cuda")
    next_ = rt.ones_like(previous)
    caps = rt.ones_like(previous)
    if cap_at:
        for vertex, value in cap_at.items():
            caps[:, vertex] = value
    next_.copy_(caps)
    factors = rt.zeros_like(previous)
    body_factor = rt.ones((worlds, 1), device="cuda")
    status = rt.zeros((worlds, 3), dtype=rt.int32, device="cuda")
    active = rt.empty((worlds, capacity), dtype=rt.int32, device="cuda")
    active_count = rt.zeros(worlds, dtype=rt.int32, device="cuda")
    positions_device = rt.tensor(np.tile(positions, (worlds, 1, 1)), dtype=rt.float32)
    anchor = rt.zeros((worlds, 1, 12))
    motion = rt.zeros_like(anchor)
    keys = rt.zeros((worlds, capacity, 2), dtype=rt.int32)
    settings = rt.zeros((worlds, 2))
    settings[:, 1] = 1e3
    queue = rt.zeros((worlds, 1, 2), dtype=rt.int32)
    sizes = rt.zeros((worlds, 2), dtype=rt.int32)
    search_motion = rt.zeros((worlds, n))
    scan = programs().contact.dat_refine.scan_geometry

    for kind, left, right in queue_items:
        sizes.zero_()
        sizes[:, kind] = 1
        queue[:, 0, :] = np.tile(np.array([left, right], dtype=np.int32), (worlds, 1))
        scan(kind, False)(
            cute.runtime.from_dlpack(anchor).mark_layout_dynamic(leading_dim=anchor.ndim - 1),
            cute.runtime.from_dlpack(curve).mark_layout_dynamic(leading_dim=curve.ndim - 1),
            cute.runtime.from_dlpack(motion).mark_layout_dynamic(leading_dim=motion.ndim - 1),
            cute.runtime.from_dlpack(active).mark_layout_dynamic(leading_dim=active.ndim - 1),
            cute.runtime.from_dlpack(active_count).mark_layout_dynamic(leading_dim=active_count.ndim - 1),
            cute.runtime.from_dlpack(coefficients).mark_layout_dynamic(leading_dim=coefficients.ndim - 1),
            cute.runtime.from_dlpack(geom).mark_layout_dynamic(leading_dim=geom.ndim - 1),
            cute.runtime.from_dlpack(integers).mark_layout_dynamic(leading_dim=integers.ndim - 1),
            cute.runtime.from_dlpack(D).mark_layout_dynamic(leading_dim=D.ndim - 1),
            cute.runtime.from_dlpack(factors).mark_layout_dynamic(leading_dim=factors.ndim - 1),
            cute.runtime.from_dlpack(keys).mark_layout_dynamic(leading_dim=keys.ndim - 1),
            cute.runtime.from_dlpack(positions_device).mark_layout_dynamic(leading_dim=positions_device.ndim - 1),
            cute.runtime.from_dlpack(F).mark_layout_dynamic(leading_dim=F.ndim - 1),
            cute.runtime.from_dlpack(settings).mark_layout_dynamic(leading_dim=settings.ndim - 1),
            cute.runtime.from_dlpack(status).mark_layout_dynamic(leading_dim=status.ndim - 1),
            cute.runtime.from_dlpack(next_).mark_layout_dynamic(leading_dim=next_.ndim - 1),
            cute.runtime.from_dlpack(previous).mark_layout_dynamic(leading_dim=previous.ndim - 1),
            cute.runtime.from_dlpack(queue).mark_layout_dynamic(leading_dim=queue.ndim - 1),
            cute.runtime.from_dlpack(sizes).mark_layout_dynamic(leading_dim=sizes.ndim - 1),
            cute.runtime.from_dlpack(search_motion).mark_layout_dynamic(leading_dim=search_motion.ndim - 1),
            0, cuda.CUstream(rt.current_stream().cuda_stream),
        )

    first = next_.clone()
    values = dict(
        I=integers,
        F=F,
        Coefficients=coefficients,
        Previous=previous,
        Next=next_,
        Caps=caps,
        Active=active,
        ActiveCount=active_count,
        Factors=factors,
        BodyFactors=body_factor,
        Count=rt.tensor(np.tile([len(pairs), 0, 0], (worlds, 1)).astype(np.int32)),
        jobs=8,
    )
    traces = []
    for iteration in range(8):
        next_.copy_(first)
        propagate, _ = propagation(values, iteration + 1)
        propagate()
        alpha = next_.numpy().astype(float)
        if traces:
            assert np.all(alpha >= traces[-1])
        coeff = coefficients.numpy().astype(float)
        normals = geom.numpy()[:, :, :3].astype(float)
        x64, d64 = (
            np.asarray(positions, dtype=float),
            np.asarray(displacement, dtype=float),
        )
        for row, pair in enumerate(pairs):
            kind, *ids = pair
            for h in range(3 if kind == 0 else 4):
                a, b = (0, h + 1) if kind == 0 else (h // 2, 2 + h % 2)
                na = normals[:, row]
                true_gap = np.sum(na * (x64[ids[a]] - x64[ids[b]]), axis=1) - float(radii[ids[a]]) - float(radii[ids[b]])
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
    assert not bool(status.numpy()[:, 2].any())
    return traces


def check_rounding():
    """Directed arithmetic never exceeds the FP64 constraint bound."""
    rng = np.random.default_rng(5123)
    worlds, n, capacity, ni = 8, 128, 256, 2048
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
    i, ff, cc = [rt.tensor(x, device="cuda") for x in (ii, f, coeff)]
    old = rt.zeros((worlds, n), device="cuda")
    nxt = rt.ones_like(old)
    active = rt.tensor(np.tile(np.arange(capacity, dtype=np.int32), (worlds, 1)))
    count = rt.full((worlds,), capacity, dtype=rt.int32, device="cuda")
    factors = rt.zeros((worlds, n), device="cuda")
    values = dict(
        I=i,
        F=ff,
        Coefficients=cc,
        Previous=old,
        Next=nxt,
        Caps=rt.ones_like(old),
        Active=active,
        ActiveCount=count,
        Factors=factors,
        BodyFactors=rt.ones((worlds, 1)),
        Count=rt.tensor(np.tile([capacity, 0, 0], (worlds, 1)).astype(np.int32)),
        jobs=8,
    )
    step, _ = propagation(values, 2)
    nxt.zero_()
    max_error = 0.0
    from tests.motosim.check_dat_refine import oracle as directed_oracle

    for iteration in range(6):
        before = nxt.numpy().astype(float)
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
        if iteration == 0:
            nxt.copy_(directed_oracle(values, 1))
        else:
            step()
        actual = nxt.numpy().astype(float)
        assert np.all(actual <= oracle + 1e-15)
        assert np.all(actual >= before)
        max_error = max(max_error, float(np.max(oracle - actual)))
        np.testing.assert_allclose(actual, oracle, rtol=5e-7, atol=1e-15)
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
        np.testing.assert_allclose(trace[1][:, 1:], 0.085 + 0.85 * 0.05, atol=2e-8)
        third_party = trace[1][0].tolist()
        x[0, 2], d[0, 2] = 1, -1
        trace = run(worlds, x, d, pairs)
        np.testing.assert_allclose(trace[0], 0.85 / 2, atol=2e-8)
        opposing = trace[0][0].tolist()
        # Both VT and EE preserve the sum of endpoint radii at every pass.
        thick = np.full(4, .1, np.float32)
        thick_trace = run(worlds, x, d, pairs, thickness=thick)
        np.testing.assert_allclose(thick_trace[0], .85 * .8 / 2, atol=3e-8)
        xe = np.array([[-1,0,1],[1,0,1],[0,-1,0],[0,1,0]],np.float32)
        de = np.array([[0,0,-1],[0,0,-1],[0,0,1],[0,0,1]],np.float32)
        run(worlds, xe, de, [[1,0,1,2,3]], thickness=thick)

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
