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
    nf = 4 * n + 3
    ii = np.zeros((worlds, ni), np.int32)
    ii[:, Field.collision_thickness] = 3 * n + 2
    ii[:, Field.body_count] = bodies
    if bodies:
        assert vertex_bodies is not None
        ii[:, Field.vertex_body] = 200
        ii[:, 200 : 200 + n] = vertex_bodies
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
    ff[:, 4 * n + 2] = 1e-6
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
    curve = rt.zeros((worlds, n if bodies else 1, 5), device="cuda")
    if curves is not None:
        curve.copy_(np.asarray(np.tile(curves, (worlds, 1, 1))))
    geom = rt.zeros((worlds, capacity, 10), device="cuda")
    geom[:, :, 2] = 1
    coefficients = rt.empty((worlds, capacity, 8), device="cuda")
    previous = rt.zeros((worlds, n + bodies), device="cuda")
    next_ = rt.ones_like(previous)
    caps = rt.ones_like(previous)
    if cap_at:
        for vertex, value in cap_at.items():
            caps[:, vertex] = value
    next_.copy_(caps)
    factors = rt.zeros((worlds, n), device="cuda")
    body_factor = rt.ones((worlds, 1), device="cuda")
    status = rt.zeros((worlds, 3), dtype=rt.int32, device="cuda")
    active = rt.empty((worlds, capacity), dtype=rt.int32, device="cuda")
    active_count = rt.zeros(worlds, dtype=rt.int32, device="cuda")
    positions_device = rt.tensor(np.tile(positions, (worlds, 1, 1)), dtype=rt.float32)
    anchor = rt.zeros((worlds, max(1, bodies), 12))
    motion = rt.zeros_like(anchor)
    keys = rt.zeros((worlds, capacity, 2), dtype=rt.int32)
    settings = rt.zeros((worlds, 2))
    settings[:, 1] = 1e3
    queue = rt.zeros((worlds, 1, 2), dtype=rt.int32)
    sizes = rt.zeros((worlds, 2), dtype=rt.int32)
    search_motion = rt.zeros((worlds, n))
    scan = programs().contact.dat_refine.scan_geometry

    count = rt.tensor(np.tile([len(pairs), 0, 0], (worlds, 1)).astype(np.int32))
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
        Count=count,
        jobs=8,
    )
    shift, _ = propagation(values, 2)
    traces = []
    for iteration in range(2):
        if iteration == 0:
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

        else:
            shift()
        alpha = next_.numpy().astype(float)
        if traces:
            assert np.all(alpha >= traces[-1])
        coeff = coefficients.numpy().astype(float)
        normals = geom.numpy()[:, :, :3].astype(float)
        x64, d64 = (
            np.asarray(positions, dtype=float),
            np.asarray(displacement, dtype=float),
        )
        if iteration:
            expected = pair_oracle(
                coeff, pairs, traces[0], caps.numpy(), owner_ids, float(ff[0, 3 * n])
            )
            np.testing.assert_allclose(alpha, expected, rtol=3e-7, atol=1e-12)
            assert np.all(alpha <= expected + 1e-12)
            baseline = next_.clone()
            next_.copy_(np.asarray(traces[0], dtype=rt.float32))
            graph = rt.Graph()
            with graph.capture():
                shift()
            for _ in range(3):
                next_.copy_(np.asarray(traces[0], dtype=rt.float32))
                graph.replay()
                assert np.array_equal(next_.numpy(), baseline.numpy())
        effective = alpha[:, owner_ids]
        for row, pair in enumerate(pairs):
            kind, *ids = pair
            for h in range(3 if kind == 0 else 4):
                a, b = (0, h + 1) if kind == 0 else (h // 2, 2 + h % 2)
                na = normals[:, row]
                true_gap = np.sum(na * (x64[ids[a]] - x64[ids[b]]), axis=1)

                def contribution(v, sign):
                    if bodies:
                        assert vertex_bodies is not None and curves is not None
                        if vertex_bodies[v] < 0:
                            return sign * np.sum(na * d64[v], axis=1)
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
    assert not bool(status.numpy()[:, 2].any())
    return traces


def pair_oracle(coeff, pairs, baseline, caps, owners, gamma):
    """FP64 bounds from the documented cross-side inequalities."""
    result = caps.astype(float).copy()
    for w in range(len(result)):
        for row, (kind, *ids) in enumerate(pairs):
            c = coeff[w, row, 4:]
            base = baseline[w, owners[ids]]
            for h in range(3 if kind == 0 else 4):
                a, b = (0, h + 1) if kind == 0 else (h // 2, 2 + h % 2)
                closing = max(-c[a], 0) + max(-c[b], 0)
                if closing:
                    available = gamma * coeff[w, row, h]
                    available += max(c[a], 0) * base[a] + max(c[b], 0) * base[b]
                    bound = min(1.0, max(0.0, available / closing))
                    for i in (a, b):
                        if c[i] < 0:
                            owner = owners[ids[i]]
                            result[w, owner] = min(result[w, owner], bound)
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
