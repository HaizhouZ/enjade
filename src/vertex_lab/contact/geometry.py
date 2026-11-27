# SPDX-License-Identifier: Apache-2.0
# ruff: noqa: E741
"""Shared mesh and primitive contact geometry and conservative bounds."""

from vertex_lab.contact.views import _feature_ids, _reduce_key
import cutlass
from cutlass import cute
from vertex_lab.common.math import nextafter

from vertex_lab.common.fields import Field
from vertex_lab.common.fields import ShapeField as S
from vertex_lab.common.math import cross, dot
from vertex_lab.common.views import leading_slice, local_arrays
from vertex_lab.contact.views import ShapeStateData
from vertex_lab.model.body_math import quaternion_matrix, pose_matrix


@cute.jit
def pair_fraction(ca, cb, gap, previous_a, previous_b, gamma, bound):
    closing = cute.math.add(max(-ca, 0.0), max(-cb, 0.0), rounding=cute.math.RoundingMode.UP)
    bound[0] = 1.0
    if closing > 0:
        budget = cute.math.mul(gamma, gap, rounding=cute.math.RoundingMode.DOWN)
        budget = cute.math.fma(max(ca, 0.0), previous_a, budget, rounding=cute.math.RoundingMode.DOWN)
        budget = cute.math.fma(max(cb, 0.0), previous_b, budget, rounding=cute.math.RoundingMode.DOWN)
        if budget < closing:
            bound[0] = max(0.0, cute.math.div(budget, closing, rounding=cute.math.RoundingMode.DOWN))


@cute.jit
def vertex_witness(point, corner, out, bary):
    if cutlass.const_expr(bary is not None):
        assert bary is not None
        for k in cutlass.range_constexpr(3):
            bary[k] = cutlass.Float32(k == corner)
    for k in cutlass.range_constexpr(3):
        out[k] = point[k]


@cute.jit
def closest_triangle(a, b, c, p, out, dtype=cutlass.Float32, bary=None):
    ab, ac, ap, bp, cp = local_arrays(5, (3,), dtype)
    for k in cutlass.range_constexpr(3):
        ab[k] = b[k] - a[k]
        ac[k] = c[k] - a[k]
        ap[k] = p[k] - a[k]
        bp[k] = p[k] - b[k]
        cp[k] = p[k] - c[k]
    d1 = dtype(dot(ab, ap))
    d2 = dtype(dot(ac, ap))
    d3 = dtype(dot(ab, bp))
    d4 = dtype(dot(ac, bp))
    d5 = dtype(dot(ab, cp))
    d6 = dtype(dot(ac, cp))
    vc = dtype(d1 * d4 - d3 * d2)
    vb = dtype(d5 * d2 - d1 * d6)
    va = dtype(d3 * d6 - d5 * d4)
    if d1 <= 0 and d2 <= 0:
        vertex_witness(a, 0, out, bary)
    elif d3 >= 0 and d4 <= d3:
        vertex_witness(b, 1, out, bary)
    elif d6 >= 0 and d5 <= d6:
        vertex_witness(c, 2, out, bary)
    elif vc <= 0 and d1 >= 0 and d3 <= 0:
        if cutlass.const_expr(bary is not None):
            assert bary is not None
            v = dtype(d1 / (d1 - d3))
            bary[0], bary[1], bary[2] = 1.0 - v, v, 0.0
        for k in cutlass.range_constexpr(3):
            out[k] = a[k] + ab[k] * (d1 / (d1 - d3))
    elif vb <= 0 and d2 >= 0 and d6 <= 0:
        if cutlass.const_expr(bary is not None):
            assert bary is not None
            v = dtype(d2 / (d2 - d6))
            bary[0], bary[1], bary[2] = 1.0 - v, 0.0, v
        for k in cutlass.range_constexpr(3):
            out[k] = a[k] + ac[k] * (d2 / (d2 - d6))
    elif va <= 0 and d4 - d3 >= 0 and d5 - d6 >= 0:
        if cutlass.const_expr(bary is not None):
            assert bary is not None
            v = dtype((d4 - d3) / ((d4 - d3) + (d5 - d6)))
            bary[0], bary[1], bary[2] = 0.0, 1.0 - v, v
        for k in cutlass.range_constexpr(3):
            out[k] = b[k] + (c[k] - b[k]) * ((d4 - d3) / ((d4 - d3) + (d5 - d6)))
    else:
        inv = dtype(1.0 / (va + vb + vc))
        if cutlass.const_expr(bary is not None):
            assert bary is not None
            bary[0], bary[1], bary[2] = 1.0 - vb * inv - vc * inv, vb * inv, vc * inv
        for k in cutlass.range_constexpr(3):
            out[k] = a[k] + ab[k] * (vb * inv) + ac[k] * (vc * inv)


@cute.jit
def clamp(x, lo, hi):
    return min(max(x, lo), hi)


def norm(a):
    return cute.math.sqrt(dot(a, a))


@cute.jit
def unit(a, out):
    length = cutlass.Float32(norm(a))
    for k in cutlass.range_constexpr(3):
        out[k] = (a[k] * (1.0 / length) if length > 0 else 0.0)


@cute.jit
def diff_product(a, b, c, d, out):
    # Keep the separately rounded product and both original fused operations.
    cd = cutlass.Float32(c * d)
    err = cutlass.Float32(cute.math.fma(-c, d, cd))
    out[0] = cute.math.fma(a, b, -cd) + err


@cute.jit
def separating_edge_normal(points, normal, valid):
    """Certify a separating normal for two skew edges using FP32 arithmetic."""
    hi1, lo1, hi2, lo2, axis = local_arrays(5, (3,), cutlass.Float32)
    product = cute.make_rmem_tensor(cute.make_layout((1,)), cutlass.Float32)
    for k in cutlass.range_constexpr(3):
        for edge in cutlass.range_constexpr(2):
            a = points[2 * edge + 1, k]
            b = points[2 * edge, k]
            hi = cutlass.Float32(a - b)
            bv = cute.math.add(a, -hi)
            av = cute.math.add(hi, bv)
            lo = cute.math.add(cute.math.add(a, -av), cute.math.add(bv, -b))
            if edge == 0:
                hi1[k], lo1[k] = hi, lo
            else:
                hi2[k], lo2[k] = hi, lo
    squared = cutlass.Float32(0)
    direction = cutlass.Float32(0)
    for k in cutlass.range_constexpr(3):
        a, b = (k + 1) % 3, (k + 2) % 3
        diff_product(hi1[a], hi2[b], hi1[b], hi2[a], product)
        axis[k] = product[0] + (hi1[a] * lo2[b] + lo1[a] * hi2[b]) - (
            hi1[b] * lo2[a] + lo1[b] * hi2[a]
        )
        squared = cute.math.fma(axis[k], axis[k], squared)
        direction = cute.math.fma(axis[k], points[0, k] - points[2, k], direction)
    valid[0] = squared > 0 and cute.math.isfinite(squared) and direction != 0
    if valid[0]:
        length = cute.math.sqrt(squared)
        for k in cutlass.range_constexpr(3):
            normal[k] = (axis[k] / length if direction > 0 else -axis[k] / length)
            valid[0] = valid[0] and cute.math.isfinite(normal[k])
        for h in cutlass.range_constexpr(4):
            value = cutlass.Float32(0)
            for k in cutlass.range_constexpr(3):
                value = cute.math.fma(normal[k], points[h // 2, k], value, rounding=cute.math.RoundingMode.DOWN)
                value = cute.math.fma(-normal[k], points[2 + h % 2, k], value, rounding=cute.math.RoundingMode.DOWN)
            valid[0] = valid[0] and value > 0


@cute.jit
def edge_separation(edge, offset, out):
    """Point-to-line separation without subtracting nearly equal closest points."""
    cross_value = cute.make_rmem_tensor(cute.make_layout((3,)), cutlass.Float32)
    product = cute.make_rmem_tensor(cute.make_layout((1,)), cutlass.Float32)
    squared = cutlass.Float32(0)
    for k in cutlass.range_constexpr(3):
        a, b = (k + 1) % 3, (k + 2) % 3
        diff_product(offset[a], edge[b], offset[b], edge[a], product)
        cross_value[k] = product[0]
        squared = cute.math.fma(edge[k], edge[k], squared)
    if squared > 0:
        for k in cutlass.range_constexpr(3):
            a, b = (k + 1) % 3, (k + 2) % 3
            diff_product(edge[a], cross_value[b], edge[b], cross_value[a], product)
            out[k] = product[0] / squared


@cute.jit
def interior_separation(u, v, offset, out):
    """Project onto the feature normal without subtracting near-coincident points."""
    normal = cute.make_rmem_tensor(cute.make_layout((3,)), cutlass.Float32)
    product = cute.make_rmem_tensor(cute.make_layout((1,)), cutlass.Float32)
    squared = cutlass.Float32(0)
    for k in cutlass.range_constexpr(3):
        a, b = (k + 1) % 3, (k + 2) % 3
        diff_product(u[a], v[b], u[b], v[a], product)
        normal[k] = product[0]
        squared += normal[k] * normal[k]
    if squared > 0:
        signed_distance = cutlass.Float32(0)
        for k in cutlass.range_constexpr(3):
            normal[k] /= cute.math.sqrt(squared)
            signed_distance = cute.math.fma(offset[k], normal[k], signed_distance)
        for k in cutlass.range_constexpr(3):
            out[k] = signed_distance * normal[k]


@cute.jit
def edge_st(p1, q1, p2, q2, out, epsilon=None, dtype=cutlass.Float32):
    d1, d2, r = local_arrays(3, (3,), dtype)
    den, numerator = local_arrays(2, (1,), dtype)
    for k in cutlass.range_constexpr(3):
        d1[k] = q1[k] - p1[k]
        d2[k] = q2[k] - p2[k]
        r[k] = p1[k] - p2[k]
    a = dtype(dot(d1, d1))
    e = dtype(dot(d2, d2))
    f = dtype(dot(d2, r))
    out[0] = 0.0
    out[1] = 0.0
    # A physical displacement tolerance must not collapse valid short edges.
    if (a == 0.0 and e == 0.0) if epsilon is None else (a <= epsilon and e <= epsilon):
        pass
    elif (a == 0.0) if epsilon is None else (a <= epsilon):
        out[1] = clamp(f / e, 0.0, 1.0)
    elif (e == 0.0) if epsilon is None else (e <= epsilon):
        out[0] = clamp(-dot(d1, r) / a, 0.0, 1.0)
    else:
        c = dtype(dot(d1, r))
        b = dtype(dot(d1, d2))
        if cutlass.const_expr(epsilon is None):
            # |d1 x d2|^2 avoids subtracting nearly equal rounded dot products.
            axis, bridge = local_arrays(2, (3,), dtype)
            for k in cutlass.range_constexpr(3):
                diff_product(
                    d1[(k + 1) % 3],
                    d2[(k + 2) % 3],
                    d1[(k + 2) % 3],
                    d2[(k + 1) % 3],
                    den,
                )
                axis[k] = den[0]
                diff_product(
                    d2[(k + 1) % 3],
                    r[(k + 2) % 3],
                    d2[(k + 2) % 3],
                    r[(k + 1) % 3],
                    numerator,
                )
                bridge[k] = numerator[0]
            den[0] = dot(axis, axis)
            numerator[0] = dot(bridge, axis)
        else:
            diff_product(a, e, b, b, den)
            diff_product(b, f, c, e, numerator)
        si = dtype(clamp(numerator[0] / den[0], 0.0, 1.0) if den[0] > 0 else 0.0)
        ti = dtype((b * si + f) / e)
        if ti < 0:
            out[0] = clamp(-c / a, 0.0, 1.0)
        elif ti > 1:
            out[0] = clamp((b - c) / a, 0.0, 1.0)
            out[1] = 1.0
        else:
            out[0] = si
            out[1] = ti


@cute.jit
def robust_normal(a, b, c, d, out, length_scale=1.0):
    v, w, ref, bridge, axis, temp = local_arrays(6, (3,), cutlass.Float32)
    for k in cutlass.range_constexpr(3):
        v[k] = b[k] - a[k]
        w[k] = d[k] - c[k]
    lv = cutlass.Float32(norm(v))
    lw = cutlass.Float32(norm(w))
    for k in cutlass.range_constexpr(3):
        v[k] = (v[k] * (1.0 / lv) if lv > 1e-6 * length_scale else 0.0)
        w[k] = (w[k] * (1.0 / lw) if lw > 1e-6 * length_scale else 0.0)
    cross(v, w, temp)
    if norm(temp) > 1e-6:
        unit(temp, out)
    else:
        for k in cutlass.range_constexpr(3):
            ref[k] = (v[k] if norm(v) > 1e-6 else w[k])
        if norm(ref) <= 1e-6:
            for k in cutlass.range_constexpr(3):
                out[k] = cutlass.Float32(k == 0)
        else:
            found = cutlass.Int32(0)
            for k in cutlass.range_constexpr(3):
                bridge[k] = 0.5 * ((c[k] + d[k]) - (a[k] + b[k]))
            if norm(bridge) > 1e-6 * length_scale:
                unit(bridge, axis)
                cross(ref, axis, temp)
                if norm(temp) > 1e-6:
                    unit(temp, out)
                    found = 1
            if found == 0:
                for k in cutlass.range_constexpr(3):
                    axis[k] = (cutlass.Float32(k == 1) if abs(ref[0]) > 0.9 else cutlass.Float32(k == 0))
                cross(ref, axis, temp)
                if norm(temp) > 1e-6:
                    unit(temp, out)
                else:
                    for k in cutlass.range_constexpr(3):
                        axis[k] = cutlass.Float32(k == 2)
                    cross(ref, axis, temp)
                    if norm(temp) > 1e-6:
                        unit(temp, out)
                    else:
                        for k in cutlass.range_constexpr(3):
                            out[k] = cutlass.Float32(k == 0)


@cute.jit
def mesh_ids(I, kind, left, right, ids):
    if kind == 0:
        ids[0] = left
        for h in cutlass.range_constexpr(3):
            ids[h + 1] = I[I[Field.surface_tri_indices] + right * 3 + h]
    else:
        for h in cutlass.range_constexpr(2):
            ids[h] = I[I[Field.surface_edge_indices] + left * 4 + h + 2]
            ids[h + 2] = I[I[Field.surface_edge_indices] + right * 4 + h + 2]


@cute.jit
def pair_geometry(kind, x, weights, normal, distance, epsilon=None):
    """Shared closest features; physical geometry stays centered and unnormalized.

    DAT supplies its own degeneracy tolerance and preserves its original
    world-coordinate projection and distance rounding.
    """
    a, b, c, d, point, bary = local_arrays(6, (3,), cutlass.Float32)
    st = cute.make_rmem_tensor(cute.make_layout((2,)), cutlass.Float32)
    for k in cutlass.range_constexpr(3):
        if cutlass.const_expr(epsilon is None):
            a[k] = 0.0
            b[k] = x[1, k] - x[0, k]
            c[k] = x[2, k] - x[0, k]
            d[k] = x[3, k] - x[0, k]
        else:
            a[k] = x[0, k]
            b[k] = x[1, k]
            c[k] = x[2, k]
            d[k] = x[3, k]
    if kind == 0:
        closest_triangle(b, c, d, a, point, bary=bary)
        weights[0] = 1.0
        for j in cutlass.range_constexpr(3):
            weights[j + 1] = -bary[j]
    else:
        edge_st(a, b, c, d, st, epsilon)
        weights[0] = 1.0 - st[0]
        weights[1] = st[0]
        weights[2] = -(1.0 - st[1])
        weights[3] = -st[1]
    for k in cutlass.range_constexpr(3):
        if kind == 0:
            normal[k] = a[k] - point[k]
        elif cutlass.const_expr(epsilon is None):
            normal[k] = st[0] * b[k] - (c[k] + st[1] * (d[k] - c[k]))
        else:
            normal[k] = 0.0
            for j in cutlass.range_constexpr(4):
                normal[k] += weights[j] * x[j, k]
    if cutlass.const_expr(epsilon is not None):
        assert epsilon is not None
        magnitude = cutlass.Float32(norm(normal))
        if kind == 0:
            distance[0] = magnitude
        else:
            for k in cutlass.range_constexpr(3):
                point[k] = c[k] + st[1] * (d[k] - c[k]) - (a[k] + st[0] * (b[k] - a[k]))
            distance[0] = norm(point)
        for k in cutlass.range_constexpr(3):
            normal[k] /= max(magnitude, 1e-30)


@cute.jit
def projected_gap(kind, values, result):
    if kind == 0:
        result[0] = max(
            values[0] - max(values[1], max(values[2], values[3])),
            min(values[1], min(values[2], values[3])) - values[0],
        )
    else:
        result[0] = max(
            min(values[0], values[1]) - max(values[2], values[3]),
            min(values[2], values[3]) - max(values[0], values[1]),
        )


@cute.jit
def rigid_support(state, w, shape, d, origin, out):
    Shapes, Data, Vertices = (
        state.shapes,
        state.data,
        state.vertices,
    )
    Pose = state.pose
    body = Shapes[shape, 1]
    kind = Shapes[shape, 0]
    rotation = cute.make_rmem_tensor(cute.make_layout((3, 3)), cutlass.Float32)
    body_d, local_d, point, local = local_arrays(4, (3,), cutlass.Float32)
    pose_matrix(Pose, w, body, rotation)
    for k in cutlass.range_constexpr(3):
        body_d[k] = 0.0
        for j in cutlass.range_constexpr(3):
            body_d[k] += rotation[j, k] * d[j]
    for k in cutlass.range_constexpr(3):
        local_d[k] = 0.0
        for j in cutlass.range_constexpr(3):
            local_d[k] += Data[shape, 3 + 3 * j + k] * body_d[j]
    if kind == 4:
        best = cutlass.Float32(-3.402823466e38)
        for j in cutlass.range(Shapes[shape, 3]):
            vertex = Shapes[shape, 2] + j
            value = cutlass.Float32(0)
            for k in cutlass.range_constexpr(3):
                value += Vertices[vertex, k] * local_d[k]
            if value > best:
                best = value
                for k in cutlass.range_constexpr(3):
                    point[k] = Vertices[vertex, k]
    elif kind == 1:
        for k in cutlass.range_constexpr(3):
            point[k] = (Data[shape, 12 + k] if local_d[k] >= 0 else -Data[shape, 12 + k])
    elif kind == 3:
        length = cute.math.sqrt(local_d[0] * local_d[0] + local_d[1] * local_d[1])
        for k in cutlass.range_constexpr(2):
            point[k] = (Data[shape, 12] * local_d[k] / max(length, 1e-30) if length > 0 else 0.0)
        point[2] = (Data[shape, 13] if local_d[2] >= 0 else -Data[shape, 13])
    else:
        spherical_length = cute.math.sqrt(dot(local_d, local_d))
        for k in cutlass.range_constexpr(3):
            point[k] = (Data[shape, 12] * local_d[k] / max(spherical_length, 1e-30) if spherical_length > 0 else (Data[shape, 12] if k == 0 else 0.0))
        if kind == 2:
            point[2] += (Data[shape, 13] if local_d[2] >= 0 else -Data[shape, 13])
    for k in cutlass.range_constexpr(3):
        local[k] = Data[shape, k]
        for j in cutlass.range_constexpr(3):
            local[k] += Data[shape, 3 + 3 * k + j] * point[j]
    for k in cutlass.range_constexpr(3):
        out[k] = Pose[w, body, k] - origin[k]
        for j in cutlass.range_constexpr(3):
            out[k] += rotation[k, j] * local[j]


@cute.jit
def shape_axis(state, w, shape, origin, center, axis):
    Shapes, Data, Pose = state.shapes, state.data, state.pose
    body = Shapes[shape, 1]
    R = cute.make_rmem_tensor(cute.make_layout((3, 3)), cutlass.Float32)
    pose_matrix(Pose, w, body, R)
    for k in cutlass.range_constexpr(3):
        center[k] = Pose[w, body, k] - origin[k]
        axis[k] = 0.0
        for j in cutlass.range_constexpr(3):
            center[k] += R[k, j] * Data[shape, j]
            axis[k] += R[k, j] * Data[shape, 5 + 3 * j]


@cute.jit
def segment_witness(p0, p1, q0, q1, left, right, centered=False):
    st = cute.make_rmem_tensor(cute.make_layout((2,)), cutlass.Float32)
    edge_st(p0, p1, q0, q1, st, epsilon=0)
    if centered:
        aa = cutlass.Float32(0)
        ab = cutlass.Float32(0)
        bb = cutlass.Float32(0)
        ap = cutlass.Float32(0)
        bp = cutlass.Float32(0)
        u, v = local_arrays(2, (3,), cutlass.Float32)
        for k in cutlass.range_constexpr(3):
            u[k] = p1[k] - p0[k]
            v[k] = q1[k] - q0[k]
            delta = q0[k] - p0[k]
            aa += u[k] * u[k]
            ab += u[k] * v[k]
            bb += v[k] * v[k]
            ap += delta * u[k]
            bp += delta * v[k]
        cross_square = cutlass.Float32(0)
        product = cute.make_rmem_tensor(cute.make_layout((1,)), cutlass.Float32)
        for k in cutlass.range_constexpr(3):
            diff_product(
                u[(k + 1) % 3], v[(k + 2) % 3],
                u[(k + 2) % 3], v[(k + 1) % 3], product,
            )
            cross_square += product[0] * product[0]
        if aa > 0 and bb > 0 and cross_square <= 1e-14 * aa * bb:
            lo = max(0.0, min(ap / aa, (ap + ab) / aa))
            hi = min(1.0, max(ap / aa, (ap + ab) / aa))
            if lo <= hi:
                st[0] = cutlass.Float32((lo + hi) * 0.5)
                st[1] = cutlass.Float32(
                    min(1.0, max(0.0, (st[0] * ab - bp) / bb))
                )
    for k in cutlass.range_constexpr(3):
        left[k] = p0[k] + st[0] * (p1[k] - p0[k])
        right[k] = q0[k] + st[1] * (q1[k] - q0[k])


@cute.jit
def segment_triangle(p0, p1, a, b, c, left, right):
    best = cutlass.Float32(3.402823466e38)
    x, y, bary = local_arrays(3, (3,), cutlass.Float32)
    edge0, edge1 = local_arrays(2, (3,), cutlass.Float32)
    for feature in cutlass.range(5):
        if feature < 2:
            for k in cutlass.range_constexpr(3):
                x[k] = p0[k] if feature == 0 else p1[k]
            closest_triangle(a, b, c, x, y, bary=bary)
        else:
            edge = feature - 2
            for k in cutlass.range_constexpr(3):
                edge0[k] = a[k] if edge == 0 else b[k] if edge == 1 else c[k]
                edge1[k] = b[k] if edge == 0 else c[k] if edge == 1 else a[k]
            segment_witness(p0, p1, edge0, edge1, x, y)
        square = cutlass.Float32(0)
        for k in cutlass.range_constexpr(3):
            square += (x[k] - y[k]) * (x[k] - y[k])
        if square < best:
            best = square
            for k in cutlass.range_constexpr(3):
                left[k], right[k] = x[k], y[k]
                # The remaining closest feature is a segment crossing the face interior.
    u, v, d, r, crossed = local_arrays(5, (3,), cutlass.Float32)
    for k in cutlass.range_constexpr(3):
        u[k], v[k], d[k], r[k] = b[k] - a[k], c[k] - a[k], p1[k] - p0[k], p0[k] - a[k]
    cross(d, v, crossed)
    det = dot(u, crossed)
    if det != 0:
        s = dot(r, crossed) / det
        cross(r, u, crossed)
        t = dot(d, crossed) / det
        along = dot(v, crossed) / det
        if s >= 0 and t >= 0 and s + t <= 1 and along >= 0 and along <= 1:
            for k in cutlass.range_constexpr(3):
                left[k] = p0[k] + along * d[k]
                right[k] = left[k]


@cute.jit
def pair_distance(
    state,
    Result,
    Status,
    w,
    row,
    a_id,
    b_id,
    Normals=None,
    feature=None,
    canonical=None,
):
    if state.pose.shape[2] == 12:
        from vertex_lab.contact.affine_geometry import pair_distance as affine_distance
        affine_distance(state, Result, Status, w, row, a_id, b_id, Normals, feature, canonical)
    else:
        Shapes, Data, Triangles = (
            state.shapes,
            state.data,
            state.triangles,
        )
        Q, Pose = state.positions, state.pose
        valid = cutlass.Boolean(False)
        if a_id >= 0:
            if Shapes[a_id, 0] == 0 or Shapes[a_id, 0] == 2:
                if b_id < 0:
                    valid = True
                else:
                    valid = Shapes[b_id, 0] == 0 or Shapes[b_id, 0] == 2
            elif Shapes[a_id, 0] == 3 and b_id < 0:
                valid = (
                    (-1 - b_id >= Triangles.shape[0])
                    if feature is None
                    else (feature[2] < 0)
                )
        Status[w, row, 0], Status[w, row, 1] = 3, 0
        for k in cutlass.range_constexpr(7):
            Result[w, row, k] = 0.0
        if cutlass.const_expr(Normals is not None):
            assert Normals is not None
            for k in cutlass.range_constexpr(3):
                Normals[w, row, k] = 0.0
        if valid:
            origin, p0, p1, center, axis, left, right = local_arrays(7, (3,), cutlass.Float32)
            for k in cutlass.range_constexpr(3):
                origin[k] = Pose[w, Shapes[a_id, 1], k]
            shape_axis(state, w, a_id, origin, center, axis)
            half = (Data[a_id, 13] if Shapes[a_id, 0] == 2 else 0.0)
            for k in cutlass.range_constexpr(3):
                p0[k] = center[k] - half * axis[k]
                p1[k] = center[k] + half * axis[k]
            rb = cutlass.Float32(0)
            if b_id < 0:
                triangle = -1 - b_id
                feature_edge = cutlass.Boolean(False)
                if cutlass.const_expr(feature is not None):
                    assert feature is not None
                    feature_edge = feature[3] < 0
                if (
                    (triangle >= Triangles.shape[0])
                    if feature is None
                    else (feature[2] < 0)
                ):
                    for k in cutlass.range_constexpr(3):
                        right[k] = (
                            Q[
                                w,
                                triangle - Triangles.shape[0]
                                if feature is None
                                else feature[1],
                                k,
                            ]
                            - origin[k]
                        )
                    if Shapes[a_id, 0] != 3:
                        segment_witness(p0, p1, right, right, left, right)
                elif feature_edge:
                    if cutlass.const_expr(feature is not None):
                        assert feature is not None
                        q0, q1 = local_arrays(2)
                        for k in cutlass.range_constexpr(3):
                            q0[k] = Q[w, feature[1], k] - origin[k]
                            q1[k] = Q[w, feature[2], k] - origin[k]
                        segment_witness(p0, p1, q0, q1, left, right)
                else:
                    triangle_points = cute.make_rmem_tensor(cute.make_layout((3, 3)), cutlass.Float32)
                    for corner in cutlass.range_constexpr(3):
                        for k in cutlass.range_constexpr(3):
                            triangle_points[corner, k] = (
                                Q[
                                    w,
                                    Triangles[triangle, corner]
                                    if feature is None
                                    else feature[corner + 1],
                                    k,
                                ]
                                - origin[k]
                            )
                    a = leading_slice(triangle_points, 0)
                    b = leading_slice(triangle_points, 1)
                    c = leading_slice(triangle_points, 2)
                    if Shapes[a_id, 0] == 0:
                        bary = cute.make_rmem_tensor(cute.make_layout((3,)), cutlass.Float32)
                        closest_triangle(a, b, c, center, right, bary=bary)
                        for k in cutlass.range_constexpr(3):
                            left[k] = center[k]
                    else:
                        segment_triangle(p0, p1, a, b, c, left, right)
            else:
                shape_axis(state, w, b_id, origin, center, axis)
                half_b = (Data[b_id, 13] if Shapes[b_id, 0] == 2 else 0.0)
                q0, q1 = local_arrays(2)
                for k in cutlass.range_constexpr(3):
                    q0[k] = center[k] - half_b * axis[k]
                    q1[k] = center[k] + half_b * axis[k]
                segment_witness(p0, p1, q0, q1, left, right, centered=True)
                rb = Data[b_id, 12]
            if cutlass.const_expr(canonical is not None):
                assert canonical is not None
                source_integers, world, key, contact_ids, contact_weights = canonical
                for h in cutlass.range_constexpr(4):
                    contact_weights[h] = 0.0
                contact_weights[0], contact_weights[1] = 1.0, -1.0
                if b_id < 0:
                    # Classify with the existing world-space witness, before the
                    # single final gap/normal and body-local witness construction.
                    if contact_ids[3] >= 0:
                        aa, bb, cc, target, closest, bary = local_arrays(6, (3,), cutlass.Float32)
                        for k in cutlass.range_constexpr(3):
                            mesh_origin = Q[w, contact_ids[1], k]
                            aa[k] = 0.0
                            bb[k] = Q[w, contact_ids[2], k] - mesh_origin
                            cc[k] = Q[w, contact_ids[3], k] - mesh_origin
                            world_witness = cutlass.Float32(origin[k] + right[k])
                            target[k] = world_witness - mesh_origin
                        closest_triangle(aa, bb, cc, target, closest, bary=bary)
                        for h in cutlass.range_constexpr(3):
                            contact_weights[1 + h] = -bary[h]
                    elif contact_ids[2] >= 0:
                        numerator = cutlass.Float32(0)
                        denominator = cutlass.Float32(0)
                        for k in cutlass.range_constexpr(3):
                            direction = Q[w, contact_ids[2], k] - Q[w, contact_ids[1], k]
                            world_witness = cutlass.Float32(origin[k] + right[k])
                            numerator += (
                                world_witness - Q[w, contact_ids[1], k]
                            ) * direction
                            denominator += direction * direction
                        t = min(1.0, max(0.0, numerator / max(denominator, 1e-30)))
                        contact_weights[1], contact_weights[2] = -(1 - t), -t
                    _reduce_key(world, key, contact_ids, contact_weights, source_integers=source_integers)
                    _feature_ids(world, key[0], key[1], contact_ids, analytic=True, source_integers=source_integers)
                    if contact_ids[3] < 0 and Shapes[a_id, 0] != 3:
                        q0, q1 = local_arrays(2)
                        for k in cutlass.range_constexpr(3):
                            q0[k] = Q[w, contact_ids[1], k] - origin[k]
                            q1[k] = (
                                Q[
                                    w,
                                    (contact_ids[2] if contact_ids[2] >= 0 else contact_ids[1]),
                                    k,
                                ]
                                - origin[k]
                            )
                        segment_witness(p0, p1, q0, q1, left, right)
            gap = cutlass.Float32(0)
            if Shapes[a_id, 0] == 3:
                z = cutlass.Float32(0)
                radial = cute.make_rmem_tensor(cute.make_layout((3,)), cutlass.Float32)
                for k in cutlass.range_constexpr(3):
                    z += (right[k] - center[k]) * axis[k]
                for k in cutlass.range_constexpr(3):
                    radial[k] = right[k] - center[k] - z * axis[k]
                length = cute.math.sqrt(dot(radial, radial))
                dr, dz = length - Data[a_id, 12], abs(z) - Data[a_id, 13]
                gap = cute.math.sqrt(
                    max(dr, 0) * max(dr, 0) + max(dz, 0) * max(dz, 0)
                ) + min(max(dr, dz), 0)
                rr = min(length, Data[a_id, 12])
                zz = min(Data[a_id, 13], max(-Data[a_id, 13], z))
                for k in cutlass.range_constexpr(3):
                    left[k] = (
                        center[k] + zz * axis[k] + radial[k] * rr / max(length, 1e-30)
                    )
                    if cutlass.const_expr(Normals is not None):
                        assert Normals is not None
                        component = (
                            -max(dr, 0) * radial[k] / max(length, 1e-30)
                            - max(dz, 0) * (1.0 if z >= 0 else -1.0) * axis[k]
                        )
                        boundary_normal = (-radial[k] / max(length, 1e-30) if dr >= dz else -(1.0 if z >= 0 else -1.0) * axis[k])
                        Normals[w, row, k] = (component / max(gap, 1e-30) if gap > 0 else (boundary_normal if gap == 0 else 0.0))
            else:
                square = cutlass.Float32(0)
                for k in cutlass.range_constexpr(3):
                    square += (left[k] - right[k]) * (left[k] - right[k])
                length = cute.math.sqrt(square)
                gap = length - Data[a_id, 12] - rb
                for k in cutlass.range_constexpr(3):
                    direction = (left[k] - right[k]) / max(length, 1e-30)
                    if cutlass.const_expr(Normals is not None):
                        assert Normals is not None
                        Normals[w, row, k] = (direction if gap >= 0 else 0.0)
                    left[k] -= Data[a_id, 12] * direction
                    right[k] += rb * direction
            Result[w, row, 0] = max(gap, 0)
            Status[w, row, 0], Status[w, row, 1] = (1 if gap >= 0 else 2), 1
            for k in cutlass.range_constexpr(3):
                Result[w, row, 1 + k], Result[w, row, 4 + k] = (
                    origin[k] + left[k],
                    origin[k] + right[k],
                )

            if cutlass.const_expr(canonical is not None):

                assert canonical is not None
                if b_id < 0 and canonical[3][3] < 0:
                    contact_ids, contact_weights = canonical[3], canonical[4]
                    for h in cutlass.range_constexpr(4):
                        contact_weights[h] = 0.0
                    contact_weights[0], contact_weights[1] = 1.0, -1.0
                    if contact_ids[2] >= 0:
                        numerator = cutlass.Float32(0)
                        denominator = cutlass.Float32(0)
                        for k in cutlass.range_constexpr(3):
                            direction = Q[w, contact_ids[2], k] - Q[w, contact_ids[1], k]
                            numerator += (
                                Result[w, row, 4 + k] - Q[w, contact_ids[1], k]
                            ) * direction
                            denominator += direction * direction
                        t = min(1.0, max(0.0, numerator / max(denominator, 1e-30)))
                        contact_weights[1], contact_weights[2] = -(1 - t), -t


@cute.jit
def shape_direction(state, w, shape, normal, out):
    delta = state.with_pose(state.motion)
    if cute.size(state.pose, mode=[2]) == 12:
        # An affine increment is itself a point map; its support gives the
        # minimum normal displacement over the entire shape, not one witness.
        zero, query, point = local_arrays(3)
        for k in cutlass.range_constexpr(3):
            zero[k], query[k] = 0.0, -normal[k]
        rigid_support(delta, w, shape, query, zero, point)
        value = cutlass.Float32(0)
        magnitude = cutlass.Float32(0)
        body = state.shapes[shape, 1]
        for k in cutlass.range_constexpr(3):
            value = cute.math.fma(normal[k], point[k], value, rounding=cute.math.RoundingMode.DOWN)
            magnitude += abs(normal[k] * state.motion[w, body, k])
            for j in cutlass.range_constexpr(3):
                magnitude += abs(normal[k] * state.motion[w, body, 3 + 3*j + k]) * state.radii[shape]
        out[0] = cute.math.add(value, -64 * 2**-23 * magnitude, rounding=cute.math.RoundingMode.DOWN)
    else:
        Shapes, Radii = state.shapes, state.radii
        Pose = state.pose
        body = Shapes[shape, 1]
        origin, theta, angular_direction, query, point = local_arrays(5, (3,), cutlass.Float32)
        for i in cutlass.range_constexpr(3):
            origin[i] = Pose[w, body, i]
            theta[i] = state.motion[w, body, 3 + i]
        cross(normal, theta, angular_direction)
        for i in cutlass.range_constexpr(3):
            query[i] = -angular_direction[i]
        rigid_support(state, w, shape, query, origin, point)
        value = cutlass.Float32(0)
        theta2 = cutlass.Float32(0)
        normal2 = cutlass.Float32(0)
        for i in cutlass.range_constexpr(3):
            value = cute.math.fma(
                normal[i], state.motion[w, body, i], value, rounding=cute.math.RoundingMode.DOWN
            )
            value = cute.math.fma(
                angular_direction[i], point[i], value, rounding=cute.math.RoundingMode.DOWN
            )
            theta2 = cute.math.fma(theta[i], theta[i], theta2, rounding=cute.math.RoundingMode.UP)
            normal2 = cute.math.fma(normal[i], normal[i], normal2, rounding=cute.math.RoundingMode.UP)
        infinity = cutlass.Float32(float("inf"))
        normal_length = nextafter(cute.math.sqrt(normal2), infinity)
        radius = Radii[shape]
        curvature = cute.math.mul(0.5, normal_length, rounding=cute.math.RoundingMode.UP)
        curvature = cute.math.mul(curvature, theta2, rounding=cute.math.RoundingMode.UP)
        curvature = cute.math.mul(curvature, radius, rounding=cute.math.RoundingMode.UP)
        value = cute.math.add(value, -curvature, rounding=cute.math.RoundingMode.DOWN)
        # Support/rotation inputs are FP32. Reserve rounding margin independently of
        # the physical gap; the principal-motion curvature remains the same bound.
        norm_product = cute.math.mul(normal2, theta2, rounding=cute.math.RoundingMode.UP)
        margin = cute.math.mul(
            64 * 2**-23, nextafter(cute.math.sqrt(norm_product), infinity), rounding=cute.math.RoundingMode.UP
        )
        margin = cute.math.mul(margin, radius, rounding=cute.math.RoundingMode.UP)
        out[0] = cute.math.add(value, -margin, rounding=cute.math.RoundingMode.DOWN)


@cute.jit
def vertex_shape(I, vertex):
    shape = cutlass.Int32(-1)
    if I[Field.vertex_shape] != 0:
        shape = I[I[Field.vertex_shape] + 2 * vertex] - 1
    return shape


@cute.jit
def vertex_extent(I, vertex):
    radius = cutlass.Float32(0)
    if I[Field.vertex_shape] != 0:
        radius = (I[I[Field.vertex_shape] + 2 * vertex + 1]).bitcast(cutlass.Float32)
    return radius


@cute.jit
def shape_pair_eligible(kind, left, right, I):
    valid = cutlass.Boolean(True)
    if kind == 0 and I[Field.vertex_shape] != 0:
        a = vertex_shape(I, left)
        b = vertex_shape(I, I[I[Field.surface_tri_indices] + 3 * right])
        if b >= 0:
            # Shape/triangle is owned by the shape query. Vertex/shape is
            # retained only for isolated points without an incident triangle.
            valid = (a >= 0 and a < b) or a == -1
    return valid


@cute.jit
def swept_shape_bounds(I, F, Pose, Motion, world, shape, bounds):
    # Support extrema plus whole-shape directional motion cover every fraction
    # of the existing rigid proposal, including rotation about a fixed origin.
    meta = I[Field.shape_geometry]
    shape_state = ShapeStateData.from_packed(
        I,
        F,
        meta,
        Pose,
        motion=Motion,
        shapes=True,
        data=True,
        vertices=True,
        radii=True,
    )
    Shapes, Radii = shape_state.shapes, shape_state.radii
    origin, normal, query, point = local_arrays(4, (3,), cutlass.Float32)
    motion = cute.make_rmem_tensor(cute.make_layout((1,)), cutlass.Float32)
    body = Shapes[shape, 1]
    for k in cutlass.range_constexpr(3):
        origin[k] = Pose[world, body, k]
    for axis in cutlass.range_constexpr(3):
        for side in cutlass.range_constexpr(2):
            for k in cutlass.range_constexpr(3):
                normal[k] = cutlass.Float32(k == axis) * (1 - 2 * side)
                query[k] = -normal[k]
            rigid_support(shape_state, world, shape, query, origin, point)
            shape_direction(shape_state, world, shape, normal, motion)
            pad = 64 * 2**-23 * max(1.0, abs(origin[axis]) + Radii[shape])
            sign = cutlass.Float32(1 - 2 * side)
            value = cute.math.add(
                sign * origin[axis], sign * point[axis], rounding=cute.math.RoundingMode.DOWN
            )
            value = cute.math.add(
                value, min(cutlass.Float32(0), motion[0]), rounding=cute.math.RoundingMode.DOWN
            )
            value = cute.math.add(value, -pad, rounding=cute.math.RoundingMode.DOWN)
            bounds[side, axis] = sign * value


@cute.jit
def search_bound(motion, vertex, axis, side, start, end):
    I, Delta, world = motion.integers, motion.displacement, motion.world
    curved, analytic = motion.curved, motion.analytic
    value = cutlass.Float32(0)
    if side == 0:
        value = min(start, end) - (Delta[world, vertex, 3] if curved else 0.0)
    else:
        value = max(start, end) + (Delta[world, vertex, 3] if curved else 0.0)
    if analytic and vertex_shape(I, vertex) >= 0:
        value = Delta[world, vertex, 4 + 3 * side + axis]
    return value


@cute.jit
def transform_point(Pose, world, body, local, out, affine=False):
    quat = cute.make_rmem_tensor(cute.make_layout((4,)), cutlass.Float32)
    R = cute.make_rmem_tensor(cute.make_layout((3, 3)), cutlass.Float32)
    if affine or cute.size(Pose, mode=[2]) == 12:
        for i in cutlass.range_constexpr(3):
            for j in cutlass.range_constexpr(3):
                R[i, j] = Pose[world, body, 3 + 3 * j + i]
    else:
        for k in cutlass.range_constexpr(4):
            quat[k] = Pose[world, body, 3 + k]
        quaternion_matrix(quat, R)
    for k in cutlass.range_constexpr(3):
        out[k] = Pose[world, body, k]
        for j in cutlass.range_constexpr(3):
            out[k] += R[k, j] * local[j]


@cute.jit
def plane_sample(I, F, Pose, world, vertex, normal, point, available):
    """COM-local surface sample; zero availability means no shape sample."""
    meta = I[Field.shape_geometry]
    mapping = I[meta + S.plane_map] + 2 * vertex
    shape, sample = I[mapping], I[mapping + 1]
    available[0] = 0
    if shape >= 0:
        data = I[meta + S.data] + 15 * shape
        body = I[I[meta + S.shapes] + 4 * shape + 1]
        kind = I[I[meta + S.shapes] + 4 * shape]
        R = cute.make_rmem_tensor(cute.make_layout((3, 3)), cutlass.Float32)
        d, local_d, p = local_arrays(3, (3,), cutlass.Float32)
        pose_matrix(Pose, world, body, R)
        for k in cutlass.range_constexpr(3):
            d[k] = 0.0
            for j in cutlass.range_constexpr(3):
                d[k] -= R[j, k] * normal[j]
        if kind == 1 or kind == 4:
            start = I[I[meta + S.ranges] + 2 * shape]
            face_count = I[I[meta + S.ranges] + 2 * shape + 1]
            face = cutlass.Int32(start)
            best = cutlass.Float32(-cutlass.Float32(float("inf")))
            for f in cutlass.range(face_count):
                score = cutlass.Float32(0)
                for k in cutlass.range_constexpr(3):
                    score += F[I[meta + S.normals] + 3 * (start + f) + k] * d[k]
                if score > best:
                    best, face = score, start + f
            first = I[I[meta + S.faces] + 2 * face]
            count = I[I[meta + S.faces] + 2 * face + 1]
            if sample < min(count, 4):
                corner = first + sample * count // min(count, 4)
                v = I[I[meta + S.corners] + corner]
                available[0] = 1
                for k in cutlass.range_constexpr(3):
                    point[k] = F[I[meta + S.polygon_points] + 3 * v + k]
        else:
            for k in cutlass.range_constexpr(3):
                local_d[k] = 0.0
                for j in cutlass.range_constexpr(3):
                    local_d[k] += F[data + 3 + 3 * j + k] * d[j]
            radial = cute.math.sqrt(local_d[0] * local_d[0] + local_d[1] * local_d[1])
            length = cute.math.sqrt(radial * radial + local_d[2] * local_d[2])
            for k in cutlass.range_constexpr(3):
                p[k] = F[data + 12] * local_d[k] / max(length, 1e-30)
            available[0] = (1 if sample == 0 else 0)
            if kind == 2:
                p[2] += (F[data + 13] if local_d[2] >= 0 else -F[data + 13])
                if local_d[2] == 0:
                    p[2] = (F[data + 13] if sample == 0 else -F[data + 13])
                    available[0] = 1
            elif kind == 3:
                for k in cutlass.range_constexpr(2):
                    p[k] = F[data + 12] * local_d[k] / max(radial, 1e-30)
                p[2] = (F[data + 13] if local_d[2] >= 0 else -F[data + 13])
                if radial == 0:
                    p[0] = (F[data + 12] if sample == 0 else (-F[data + 12] if sample == 2 else 0.0))
                    p[1] = (F[data + 12] if sample == 1 else (-F[data + 12] if sample == 3 else 0.0))
                    available[0] = 1
                elif local_d[2] == 0 and sample < 2:
                    p[2] = (F[data + 13] if sample == 0 else -F[data + 13])
                    available[0] = 1
            for k in cutlass.range_constexpr(3):
                point[k] = F[data + k]
                for j in cutlass.range_constexpr(3):
                    point[k] += F[data + 3 + 3 * k + j] * p[j]


@cute.jit
def plane_positions(
    I, F, Q, Pose, Prior, State, w, plane, vertex, point, previous, affine=False
):
    for k in cutlass.range_constexpr(3):
        point[k] = Q[vertex, k]
        previous[k] = F[I[Field.old_q] + 3 * vertex + k]
    if State[plane, vertex, 7, w] > 0:
        local = cute.make_rmem_tensor(cute.make_layout((3,)), cutlass.Float32)
        body = I[I[Field.vertex_body] + vertex]
        for k in cutlass.range_constexpr(3):
            local[k] = State[plane, vertex, 4 + k, w]
        transform_point(Pose, w, body, local, point, affine)
        transform_point(Prior, w, body, local, previous, affine)


@cute.jit
def local_pair_radius(
    kind, left, right, I, Motion, world, margin, Radius, analytic=False
):
    a = cutlass.Float32(0.0)
    b = cutlass.Float32(0.0)
    if kind == 0:
        a = Motion[world, left] + (vertex_extent(I, left) if analytic else 0.0)
        for h in cutlass.range_constexpr(3):
            v = I[I[Field.surface_tri_indices] + 3 * right + h]
            b = max(b, Motion[world, v] + (vertex_extent(I, v) if analytic else 0.0))
    else:
        for h in cutlass.range_constexpr(2):
            va = I[I[Field.surface_edge_indices] + 4 * left + 2 + h]
            vb = I[I[Field.surface_edge_indices] + 4 * right + 2 + h]
            a = max(a, Motion[world, va])
            b = max(b, Motion[world, vb])
    Radius[0] = margin + a + b


@cute.jit
def primitive_pair(I, left, right, pair, canonical=False):
    """Decode the native VT query identity into its actual geometry pair."""
    a = vertex_shape(I, left)
    v = I[I[Field.surface_tri_indices] + 3 * right]
    b = vertex_shape(I, v)
    pair[0] = a
    pair[1] = (b if b >= 0 else -1 - right)
    if a < 0:
        pair[0] = b
        pair[1] = -1 - I[I[Field.shape_geometry] + S.triangles] - left
    if canonical and pair[1] >= 0 and pair[0] > pair[1]:
        saved = cutlass.Int32(pair[0])
        pair[0], pair[1] = pair[1], saved


@cute.jit
def primitive_ids(I, a, b, ids):
    meta = I[Field.shape_geometry]
    proxies = I[meta + S.proxies]
    triangles = I[meta + S.triangles]
    ids[0] = I[proxies + a]
    for h in cutlass.range_constexpr(1, 4):
        ids[h] = -1
    if b >= 0:
        ids[1] = I[proxies + b]
    elif -1 - b < triangles:
        for h in cutlass.range_constexpr(3):
            ids[1 + h] = I[I[Field.surface_tri_indices] + 3 * (-1 - b) + h]
    else:
        ids[1] = -1 - b - triangles
