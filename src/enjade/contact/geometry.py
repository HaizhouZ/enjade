# SPDX-License-Identifier: LicenseRef-MITNC-1.0
# ruff: noqa: E741
"""Shared mesh and primitive contact geometry and conservative bounds."""

from enjade.contact.views import _feature_ids, _reduce_key
import cutlass
from cutlass import cute
from enjade.common.math import nextafter

from enjade.common.fields import Field
from enjade.common.fields import ShapeField as S
from enjade.common.math import cross, dot
from enjade.common.views import leading_slice, local_arrays
from enjade.contact.views import ShapeStateData
from enjade.model.body_math import inverse_frame, pose_matrix


@cute.jit
def pair_fraction(ca, cb, gap, previous_a, previous_b, gamma):
    closing = cute.math.add(max(-ca, 0.0), max(-cb, 0.0), rounding=cute.math.RoundingMode.UP)
    fraction = cutlass.Float32(1.0)
    if closing > 0:
        budget = cute.math.mul(gamma, gap, rounding=cute.math.RoundingMode.DOWN)
        budget = cute.math.fma(max(ca, 0.0), previous_a, budget, rounding=cute.math.RoundingMode.DOWN)
        budget = cute.math.fma(max(cb, 0.0), previous_b, budget, rounding=cute.math.RoundingMode.DOWN)
        if budget < closing:
            fraction = max(0.0, cute.math.div(budget, closing, rounding=cute.math.RoundingMode.DOWN))
    return fraction


@cute.jit
def vertex_witness(point, corner, out, bary):
    if cutlass.const_expr(bary is not None):
        assert bary is not None
        for k in cutlass.range_constexpr(3):
            bary[k] = cutlass.Float32(k == corner)
    for k in cutlass.range_constexpr(3):
        out[k] = point[k]


@cute.jit
def edge_witness(a, b, i, j, fraction, out, bary):
    if cutlass.const_expr(bary is not None):
        bary[i], bary[j], bary[3 - i - j] = 1.0 - fraction, fraction, 0.0
    for k in cutlass.range_constexpr(3):
        out[k] = a[k] + (b[k] - a[k]) * fraction


@cute.jit
def _delta(a, b, dtype=cutlass.Float32):
    out, = local_arrays(1, (3,), dtype)
    for k in cutlass.range_constexpr(3):
        out[k] = a[k] - b[k]
    return out


@cute.jit
def closest_triangle(a, b, c, p, out, dtype=cutlass.Float32, bary=None):
    ab, ac = _delta(b, a, dtype), _delta(c, a, dtype)
    ap, bp, cp = _delta(p, a, dtype), _delta(p, b, dtype), _delta(p, c, dtype)
    d1, d2 = dot(ab, ap), dot(ac, ap)
    d3, d4 = dot(ab, bp), dot(ac, bp)
    d5, d6 = dot(ab, cp), dot(ac, cp)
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
        edge_witness(a, b, 0, 1, dtype(d1 / (d1 - d3)), out, bary)
    elif vb <= 0 and d2 >= 0 and d6 <= 0:
        edge_witness(a, c, 0, 2, dtype(d2 / (d2 - d6)), out, bary)
    elif va <= 0 and d4 - d3 >= 0 and d5 - d6 >= 0:
        edge_witness(b, c, 1, 2, dtype((d4 - d3) / ((d4 - d3) + (d5 - d6))), out, bary)
    else:
        inv = dtype(1.0 / (va + vb + vc))
        if cutlass.const_expr(bary is not None):
            assert bary is not None
            # Keep the partition of unity in the same arithmetic as the
            # affine witness below. If cancellation reverses the sign of
            # the remainder, recover that coordinate from its subarea.
            remainder = 1.0 - vb * inv - vc * inv
            bary[0] = va * inv if remainder < 0.0 else remainder
            bary[1], bary[2] = vb * inv, vc * inv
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
def diff_product(a, b, c, d):
    # Keep the separately rounded product and both original fused operations.
    cd = cutlass.Float32(c * d)
    err = cutlass.Float32(cute.math.fma(-c, d, cd))
    return cute.math.fma(a, b, -cd) + err


@cute.jit
def _cross_component(u, v, k: cutlass.Constexpr):
    a, b = (k + 1) % 3, (k + 2) % 3
    return diff_product(u[a], v[b], u[b], v[a])


@cute.jit
def separating_edge_normal(points, normal, valid):
    """Certify a separating normal for two skew edges using FP32 arithmetic."""
    hi1, lo1, hi2, lo2, axis = local_arrays(5, (3,), cutlass.Float32)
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
        axis[k] = _cross_component(hi1, hi2, k) + (hi1[a] * lo2[b] + lo1[a] * hi2[b]) - (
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
    cross_value, = local_arrays(1, (3,), cutlass.Float32)
    squared = cutlass.Float32(0)
    for k in cutlass.range_constexpr(3):
        cross_value[k] = _cross_component(offset, edge, k)
        squared = cute.math.fma(edge[k], edge[k], squared)
    if squared > 0:
        for k in cutlass.range_constexpr(3):
            out[k] = _cross_component(edge, cross_value, k) / squared


@cute.jit
def interior_separation(u, v, offset, out):
    """Project onto the feature normal without subtracting near-coincident points."""
    normal, = local_arrays(1, (3,), cutlass.Float32)
    squared = cutlass.Float32(0)
    for k in cutlass.range_constexpr(3):
        normal[k] = _cross_component(u, v, k)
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
    d1, d2, r = _delta(q1, p1, dtype), _delta(q2, p2, dtype), _delta(p1, p2, dtype)
    a, e, f = dot(d1, d1), dot(d2, d2), dot(d2, r)
    out[0], out[1] = 0.0, 0.0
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
                axis[k] = _cross_component(d1, d2, k)
                bridge[k] = _cross_component(d2, r, k)
            den, numerator = dot(axis, axis), dot(bridge, axis)
        else:
            den, numerator = diff_product(a, e, b, b), diff_product(b, f, c, e)
        si = dtype(clamp(numerator / den, 0.0, 1.0) if den > 0 else 0.0)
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
def robust_normal(a, b, c, d, out):
    """Try the edge cross product, midpoint offset, then coordinate axes."""
    v, w = _delta(b, a), _delta(d, c)
    axis, candidate = local_arrays(2)
    for idx in cutlass.range_constexpr(2):
        edge = (v, w)[idx]
        length = norm(edge)
        if length > 1e-6:
            edge.store(edge.load() * (1.0 / length))
        else:
            edge.fill(0.)
    cross(v, w, candidate)
    if norm(candidate) > 1e-6:
        unit(candidate, out)
    else:
        out.fill(0.)
        out[0] = 1.
        if norm(v) <= 1e-6:
            v.store(w.load())
        if norm(v) > 1e-6:
            bridge = (c.load() + d.load() - (a.load() + b.load())) * 0.5
            axis.store(bridge)
            found = cutlass.Boolean(False)
            for attempt in cutlass.range_constexpr(3):
                if not found:
                    if attempt == 0:
                        if norm(axis) > 1e-6:
                            unit(axis, axis)
                        else:
                            axis.fill(0.)
                    else:
                        axis.fill(0.)
                        for k in cutlass.range_constexpr(3):
                            axis[k] = cutlass.Float32(k == (cutlass.Int32(abs(v[0]) > 0.9) if attempt == 1 else 2))
                    cross(v, axis, candidate)
                    found = norm(candidate) > 1e-6
                    if found:
                        unit(candidate, out)


@cute.jit
def _project_pair(I, F, ids, normal, a, b, thickness):
    u, v = ids[a], ids[b]
    distance = cutlass.Float32(0)
    if cutlass.const_expr(thickness):
        offset = I[Field.collision_thickness]
        distance = -F[offset + u] - F[offset + v]
    scale = F[I[Field.length_scale]]
    for k in cutlass.range_constexpr(3):
        x = F[I[Field.reference] + 3 * u + k]
        y = F[I[Field.reference] + 3 * v + k]
        scale = max(scale, max(abs(x), abs(y)))
        distance = cute.math.fma(normal[k], x, distance, rounding=cute.math.RoundingMode.DOWN)
        distance = cute.math.fma(-normal[k], y, distance, rounding=cute.math.RoundingMode.DOWN)
    return distance, scale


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
    a, b, c, d, point, bary = local_arrays(6)
    st, = local_arrays(1, (2,))
    for h in cutlass.range_constexpr(4):
        for k in cutlass.range_constexpr(3):
            value = x[h, k]
            if cutlass.const_expr(epsilon is None):
                value = 0.0 if h == 0 else value - x[0, k]
            (a, b, c, d)[h][k] = value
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
def projected_gap(kind, values):
    gap = cutlass.Float32(0)
    a, b, c, d = values[0], values[1], values[2], values[3]
    if kind == 0:
        gap = max(a - max(b, max(c, d)), min(b, min(c, d)) - a)
    else:
        gap = max(min(a, b) - max(c, d), min(c, d) - max(a, b))
    return gap


@cute.jit
def rigid_support(state, w, shape, d, origin, out, *, centered: cutlass.Constexpr = False):
    Shapes, Data, Vertices = (state.shapes, state.data, state.vertices)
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
        if cutlass.const_expr(Vertices is not None):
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
        point[2] = 0. if cutlass.const_expr(centered) else (Data[shape, 13] if local_d[2] >= 0 else -Data[shape, 13])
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
def segment_projection(p0, p1, q0, q1, st, separation):
    """Refine the signed separation on the active line or skew edge pair."""
    if st[0] > 0 and st[0] < 1:
        u = _delta(p1, p0)
        if st[1] > 0 and st[1] < 1:
            interior_separation(u, _delta(q1, q0), _delta(p0, q0), separation)
        else:
            offset, = local_arrays(1)
            for k in cutlass.range_constexpr(3):
                offset[k] = p0[k] - (q0[k] if st[1] == 0 else q1[k])
            edge_separation(u, offset, separation)
    elif st[1] > 0 and st[1] < 1:
        offset, = local_arrays(1)
        for k in cutlass.range_constexpr(3):
            offset[k] = (p0[k] if st[0] == 0 else p1[k]) - q0[k]
        edge_separation(_delta(q1, q0), offset, separation)


@cute.jit
def triangle_projection(point, a, b, c, bary, separation):
    """Use the active face or edge instead of subtracting rounded witnesses."""
    use_a, use_b, use_c = bary[0] > 0, bary[1] > 0, bary[2] > 0
    if use_a and use_b and use_c:
        interior_separation(_delta(b, a), _delta(c, a), _delta(point, a), separation)
    elif (use_a and use_b) or (use_a and use_c) or (use_b and use_c):
        u, offset = local_arrays(2)
        for k in cutlass.range_constexpr(3):
            start = a[k] if use_a else b[k]
            u[k] = (c[k] if use_c else b[k]) - start
            offset[k] = point[k] - start
        edge_separation(u, offset, separation)


@cute.jit
def segment_witness(p0, p1, q0, q1, left, right, centered=False, separation=None):
    st, = local_arrays(1, (2,), cutlass.Float32)
    if cutlass.const_expr(separation is None):
        edge_st(p0, p1, q0, q1, st, epsilon=0)
    else:
        # The cross product form remains well conditioned for skew edges.
        edge_st(p0, p1, q0, q1, st)
    if centered:
        u, v, delta = _delta(p1, p0), _delta(q1, q0), _delta(q0, p0)
        aa, ab, bb = dot(u, u), dot(u, v), dot(v, v)
        ap, bp = dot(delta, u), dot(delta, v)
        cross_square = cutlass.Float32(0)
        for k in cutlass.range_constexpr(3):
            component = _cross_component(u, v, k)
            cross_square += component * component
        if aa > 0 and bb > 0 and cross_square <= 1e-14 * aa * bb:
            lo = max(0.0, min(ap / aa, (ap + ab) / aa))
            hi = min(1.0, max(ap / aa, (ap + ab) / aa))
            if lo <= hi:
                st[0] = cutlass.Float32((lo + hi) * 0.5)
                st[1] = cutlass.Float32(min(1.0, max(0.0, (st[0] * ab - bp) / bb)))
    for k in cutlass.range_constexpr(3):
        left[k] = p0[k] + st[0] * (p1[k] - p0[k])
        right[k] = q0[k] + st[1] * (q1[k] - q0[k])
    if cutlass.const_expr(separation is not None):
        assert separation is not None
        separation.store(left.load() - right.load())
        segment_projection(p0, p1, q0, q1, st, separation)


@cute.jit
def segment_triangle(p0, p1, a, b, c, left, right, separation=None):
    best = cutlass.Float32(3.402823466e38)
    x, y, bary = local_arrays(3, (3,), cutlass.Float32)
    edge0, edge1 = local_arrays(2, (3,), cutlass.Float32)
    delta, = local_arrays(1)
    for feature in cutlass.range(5):
        if feature < 2:
            for k in cutlass.range_constexpr(3):
                x[k] = p0[k] if feature == 0 else p1[k]
            closest_triangle(a, b, c, x, y, bary=bary)
            if cutlass.const_expr(separation is not None):
                delta.store(x.load() - y.load())
                triangle_projection(x, a, b, c, bary, delta)
        else:
            edge = feature - 2
            for k in cutlass.range_constexpr(3):
                edge0[k] = a[k] if edge == 0 else b[k] if edge == 1 else c[k]
                edge1[k] = b[k] if edge == 0 else c[k] if edge == 1 else a[k]
            if cutlass.const_expr(separation is not None):
                segment_witness(p0, p1, edge0, edge1, x, y, separation=delta)
            else:
                segment_witness(p0, p1, edge0, edge1, x, y)
        square = cutlass.Float32(0)
        for k in cutlass.range_constexpr(3):
            if cutlass.const_expr(separation is not None):
                square += delta[k] * delta[k]
            else:
                square += (x[k] - y[k]) * (x[k] - y[k])
        if square < best:
            best = square
            for k in cutlass.range_constexpr(3):
                left[k], right[k] = x[k], y[k]
                if cutlass.const_expr(separation is not None):
                    separation[k] = delta[k]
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
                if cutlass.const_expr(separation is not None):
                    separation[k] = 0.


@cute.jit
def mesh_simplex(state, w, b_id, feature, origin, points):
    """Decode a vertex, edge, or face. Repeat the last vertex for lower-dimensional features."""
    triangle = -1 - b_id
    count = cutlass.Int32(3)
    if cutlass.const_expr(feature is not None):
        count = 1 if feature[2] < 0 else (2 if feature[3] < 0 else 3)
    elif triangle >= cute.size(state.triangles, mode=[0]):
        count = 1
    for h in cutlass.range_constexpr(3):
        v = cutlass.Int32(0)
        if cutlass.const_expr(feature is not None):
            v = feature[1 + min(h, count - 1)]
        elif count == 1:
            v = triangle - cute.size(state.triangles, mode=[0])
        else:
            v = state.triangles[triangle, h]
        for k in cutlass.range_constexpr(3):
            points[h, k] = state.positions[w, v, k] - origin[k]
    return count


@cute.jit
def mesh_weights(Q, w, ids, weights, witness, origin=None):
    """Project a world or origin-relative witness onto a mesh face or edge."""
    if ids[2] >= 0:
        a, b, c, target, closest, bary = local_arrays(6)
        for k in cutlass.range_constexpr(3):
            base = Q[w, ids[1], k]
            a[k] = 0.0
            b[k] = Q[w, ids[2], k] - base
            if cutlass.const_expr(origin is None):
                target[k] = witness[k] - base
            else:
                target[k] = cutlass.Float32(origin[k] + witness[k]) - base
        if ids[3] >= 0:
            for k in cutlass.range_constexpr(3):
                c[k] = Q[w, ids[3], k] - Q[w, ids[1], k]
            closest_triangle(a, b, c, target, closest, bary=bary)
            for h in cutlass.range_constexpr(3):
                weights[1 + h] = -bary[h]
        else:
            t = min(1.0, max(0.0, dot(b, target) / max(dot(b, b), 1e-30)))
            weights[1], weights[2] = -(1 - t), -t


@cute.jit
def canonical_mesh_feature(canonical):
    integers, world, key, ids, weights = canonical
    _reduce_key(world, key, ids, weights, source_integers=integers)
    _feature_ids(world, key[0], key[1], ids, analytic=True, source_integers=integers)


@cute.jit
def canonical_edge_weights(Q, w, ids, weights, origin, target):
    # Reduction can reorder the two remaining vertices.
    if ids[3] < 0:
        weights[1], weights[2], weights[3] = -1.0, 0.0, 0.0
        mesh_weights(Q, w, ids, weights, target, origin)


@cute.jit
def _shape_segment(state, w, shape, origin, center, axis, start, end):
    shape_axis(state, w, shape, origin, center, axis)
    half = state.data[shape, 13] if state.shapes[shape, 0] == 2 else 0.0
    for k in cutlass.range_constexpr(3):
        start[k] = center[k] - half * axis[k]
        end[k] = center[k] + half * axis[k]


@cute.jit
def _closest_box_edges(axes, extent, mesh, count, best, left, right, separation, repair: cutlass.Constexpr):
    p, q, x, y, delta = local_arrays(5)
    a, b, c = leading_slice(mesh, 0), leading_slice(mesh, 1), leading_slice(mesh, 2)
    for edge in cutlass.range(12):
        for k in cutlass.range_constexpr(3):
            p[k], q[k] = 0.0, 0.0
            for j in cutlass.range_constexpr(3):
                d = axes[k, j] * extent[j]
                sign = (edge & 1) if (edge // 4 + 1) % 3 == j else (edge & 2)
                side = d if sign != 0 else -d
                p[k] += -d if edge // 4 == j else side
                q[k] += d if edge // 4 == j else side
        if count == 3:
            segment_triangle(p, q, a, b, c, x, y, separation=delta if cutlass.const_expr(repair) else None)
        else:
            segment_witness(p, q, a, b, x, y, separation=delta if cutlass.const_expr(repair) else None)
        if cutlass.const_expr(not repair):
            delta.store(x.load() - y.load())
        square = dot(delta, delta)
        if square < best:
            best = square
            for k in cutlass.range_constexpr(3):
                left[k], right[k] = cutlass.Float32(x[k]), cutlass.Float32(y[k])
                separation[k] = cutlass.Float32(delta[k])
    return best


@cute.jit
def _box_mesh_distance(state, Result, Status, w, row, shape, target, Normals, feature, canonical, mesh_support):
    """Closest witnesses on a transformed solid box and a mesh simplex."""
    data, pose = state.data, state.pose
    body = state.shapes[shape, 1]
    center, extent, left, right, x, y, separation = local_arrays(7)
    frame = cute.make_rmem_tensor(cute.make_layout((3, 3)), cutlass.Float32)
    axes = cute.make_rmem_tensor(cute.make_layout((3, 3)), cutlass.Float32)
    dual = cute.make_rmem_tensor(cute.make_layout((3, 3)), cutlass.Float32)
    mesh = cute.make_rmem_tensor(cute.make_layout((3, 3)), cutlass.Float32)
    pose_matrix(pose, w, body, frame)
    for i in cutlass.range_constexpr(3):
        center[i] = pose[w, body, i]
        extent[i] = data[shape, 12 + i]
        left[i], right[i], separation[i] = 0.0, 0.0, 0.0
        for j in cutlass.range_constexpr(3):
            center[i] += frame[i, j] * data[shape, j]
            axes[i, j] = 0.0
            for k in cutlass.range_constexpr(3):
                axes[i, j] += frame[i, k] * data[shape, 3 + 3*k + j]
    valid, = local_arrays(1, (1,), cutlass.Int32)
    inverse_frame(axes, dual, valid)
    count = mesh_simplex(state, w, target, feature, center, mesh)
    a, b, c = leading_slice(mesh, 0), leading_slice(mesh, 1), leading_slice(mesh, 2)
    best = cutlass.Float32(3.402823466e38)
    overlap = cutlass.Boolean(False)
    # Rows of the inverse are face normals even under affine shear. Clip
    # simplex edges against the solid and project vertices onto face interiors.
    for h in cutlass.range(count):
        lo, hi = cutlass.Float32(0), cutlass.Float32(1)
        for k in cutlass.range_constexpr(3):
            x[k] = a[k] if h == 0 else b[k] if h == 1 else c[k]
            y[k] = b[k] if h == 0 else c[k] if h == 1 and count == 3 else a[k]
        for j in cutlass.range_constexpr(3):
            normal = leading_slice(dual, j)
            start, end = dot(normal, x), dot(normal, y)
            if start != end:
                t0 = (-extent[j] - start) / (end - start)
                t1 = (extent[j] - start) / (end - start)
                lo, hi = max(lo, min(t0, t1)), min(hi, max(t0, t1))
            elif abs(start) > extent[j]:
                hi = -1.0
            excess = abs(start) - extent[j]
            if excess > 0:
                factor = excess / dot(normal, normal)
                square = excess * factor
                v, = local_arrays(1)
                for k in cutlass.range_constexpr(3):
                    v[k] = x[k] - (factor if start > 0 else -factor) * normal[k]
                u, z = (j + 1) % 3, (j + 2) % 3
                if (square < best
                        and abs(dot(leading_slice(dual, u), v)) <= extent[u]
                        and abs(dot(leading_slice(dual, z), v)) <= extent[z]):
                    best = square
                    for k in cutlass.range_constexpr(3):
                        left[k], right[k] = v[k], x[k]
                        # Subtracting rounded witnesses at micron gaps tilts
                        # the normal enough to invalidate the support plane.
                        separation[k] = (-factor if start > 0 else factor) * normal[k]
        overlap = overlap or lo <= hi
    # All remaining closest pairs touch a box edge. This also detects a
    # large triangle slicing the box with all three triangle edges outside.
    best = _closest_box_edges(axes, extent, mesh, count, best, left, right, separation, False)
    if cutlass.const_expr(mesh_support):
        if not overlap and best > 0:
            # The projection along the unnormalized witness vector must equal
            # its squared length for a closest pair. Only refine an uncertified
            # edge result. Keep the original DAT acceptance test downstream.
            lower = -max(dot(separation, a), max(dot(separation, b), dot(separation, c)))
            for j in cutlass.range_constexpr(3):
                axis_dot = cutlass.Float32(0)
                for k in cutlass.range_constexpr(3):
                    axis_dot += axes[k, j] * separation[k]
                lower -= abs(axis_dot) * extent[j]
            scale = max(extent[0], max(extent[1], extent[2]))
            if best - lower > 32 * 2**-23 * scale * cute.math.sqrt(best):
                best = _closest_box_edges(axes, extent, mesh, count, cutlass.Float32(3.402823466e38),
                                          left, right, separation, True)
    if valid[0] != 0 and best < 3.402823466e38:
        separate = not overlap and best > 0
        distance = cute.math.sqrt(best)
        Status[w, row, 0], Status[w, row, 1] = (1 if separate else 2), 1
        Result[w, row, 0] = distance if separate else 0.0
        for k in cutlass.range_constexpr(3):
            Result[w, row, 1+k] = center[k] + left[k]
            Result[w, row, 4+k] = center[k] + right[k]
            if cutlass.const_expr(Normals is not None):
                assert Normals is not None
                Normals[w, row, k] = separation[k] / distance if separate else 0.0
        if cutlass.const_expr(canonical is not None):
            ids, weights = canonical[3], canonical[4]
            weights[0], weights[1], weights[2], weights[3] = 1.0, -1.0, 0.0, 0.0
            mesh_weights(state.positions, w, ids, weights, right, center)
            canonical_mesh_feature(canonical)
            canonical_edge_weights(state.positions, w, ids, weights, center, right)


@cute.jit
def triangle_simplex(face, tri, count, left, right):
    """Boundary witnesses. The caller certifies separation on the full features."""
    x, y, axis = local_arrays(3)
    best = cutlass.Float32(3.402823466e38)
    for edge in cutlass.range(6 if count == 3 else 1):
        if edge < 3:
            segment_triangle(leading_slice(tri, edge), leading_slice(tri, (edge+1)%3),
                             leading_slice(face, 0), leading_slice(face, 1), leading_slice(face, 2), y, x)
        else:
            segment_triangle(leading_slice(face, edge-3), leading_slice(face, (edge+1)%3),
                             leading_slice(tri, 0), leading_slice(tri, 1), leading_slice(tri, 2), x, y)
        axis.store(x.load() - y.load())
        gap = norm(axis)
        if gap < best:
            best = gap
            left.store(x.load())
            right.store(y.load())
    return best


@cute.jit
def _face_count(state, shape):
    I, F = state.packed
    count = cutlass.Int32(1)
    if shape >= 0:
        count = I[I[I[Field.shape_geometry] + S.ranges] + 2 * shape + 1]
    return count


@cute.jit
def _face_fan(state, shape, face):
    I, F = state.packed
    first, count = cutlass.Int32(0), cutlass.Int32(1)
    if shape >= 0:
        meta = I[Field.shape_geometry]
        base = I[meta + S.faces] + 2 * (I[I[meta + S.ranges] + 2 * shape] + face)
        first, count = I[meta + S.corners] + I[base], I[base + 1] - 2
    return first, count


@cute.jit
def _polygon_triangle(state, w, shape, first, fan, origin, tri):
    I, F = state.packed
    body = state.shapes[shape, 1]
    frame, = local_arrays(1, (3, 3))
    pose_matrix(state.pose, w, body, frame)
    for h in cutlass.range_constexpr(3):
        v = I[first + (0 if h == 0 else fan + h)]
        base = I[I[Field.shape_geometry] + S.polygon_points] + 3 * v
        for k in cutlass.range_constexpr(3):
            value = state.pose[w, body, k] - origin[k]
            for j in cutlass.range_constexpr(3):
                value += frame[k, j] * F[base + j]
            tri[h, k] = value


@cute.jit
def _plane_gap(state, w, poly, other, direction, origin, tri, sa, sb):
    reverse, = local_arrays(1)
    for k in cutlass.range_constexpr(3):
        reverse[k] = -direction[k]
    rigid_support(state, w, poly, reverse, origin, sa)
    lower = dot(sa, direction)
    if other >= 0:
        rigid_support(state, w, other, direction, origin, sb)
        lower -= dot(sb, direction)
    else:
        lower -= max(dot(direction, leading_slice(tri, 0)),
                     max(dot(direction, leading_slice(tri, 1)), dot(direction, leading_slice(tri, 2))))
    return lower


@cute.jit
def _polygon_distance(state, Result, Status, w, row, a_id, b_id, Normals, feature, canonical):
    """Finite face/edge enumeration using the same polygon table as plane contacts."""
    from enjade.contact.affine_geometry import pair_distance as affine_distance

    swap = state.shapes[a_id, 0] != 1 and state.shapes[a_id, 0] != 4
    poly = b_id if swap else a_id
    other = a_id if swap else b_id
    curved = cutlass.Boolean(False)
    if other >= 0:
        curved = state.shapes[other, 0] != 1 and state.shapes[other, 0] != 4
    base = other if curved else poly
    origin, left, right, x, y, axis, sa, sb, p, q = local_arrays(10)
    face, tri = local_arrays(2, (3, 3))
    for k in cutlass.range_constexpr(3):
        origin[k] = state.pose[w, state.shapes[base, 1], k]
    count = cutlass.Int32(3)
    if other < 0:
        count = mesh_simplex(state, w, other, feature, origin, tri)
    best = cutlass.Float32(3.402823466e38)
    left.fill(0.)
    right.fill(0.)
    unresolved = cutlass.Boolean(False)
    second = -1 if curved else other
    # At small gaps the difference of two FP32 witnesses can be a poor
    # normal. Compare its support bound with both solids' face normals.
    # Always project the full solids, including for containment.
    direction, u, v = local_arrays(3)
    gap = cutlass.Float32(0)
    axis.fill(0.)
    exterior = cutlass.Boolean(False)
    if curved:
        shape_axis(state, w, other, origin, p, q)
    first_count = _face_count(state, poly)
    total = first_count
    if second >= 0:
        total += _face_count(state, second)
    for f in cutlass.range(total):
        shape = poly if f < first_count else second
        index = f if f < first_count else f - first_count
        start, fans = _face_fan(state, shape, index)
        _polygon_triangle(state, w, shape, start, 0, origin, face)
        for k in cutlass.range_constexpr(3):
            u[k] = face[1, k] - face[0, k]
            v[k] = face[2, k] - face[0, k]
        cross(u, v, direction)
        size = norm(direction)
        if size > 0:
            sign = -1. if f < first_count else 1.
            for k in cutlass.range_constexpr(3):
                direction[k] *= sign / size
            if curved:
                exterior = exterior or dot(direction, p) < dot(direction, leading_slice(face, 0))
            lower = _plane_gap(state, w, poly, other, direction, origin, tri, sa, sb)
            if lower > gap:
                gap = lower
                axis.store(direction.load())
                # A support vertex projecting onto this face attains the
                # lower bound. No edge pair can improve that distance.
                generator = cutlass.Boolean(False)
                if curved and state.pose.shape[2] == 12:
                    generator = state.shapes[other, 0] == 3
                if second >= 0 or generator:
                    # Try the generator midpoint. The distance bound still
                    # uses the complete cylinder, including both cap rims.
                    if generator:
                        rigid_support(state, w, other, direction, origin, sb, centered=True)
                    for fi in cutlass.range(fans):
                        _polygon_triangle(state, w, shape, start, fi, origin, face)
                        for k in cutlass.range_constexpr(3):
                            x[k] = sb[k] if f < first_count else sa[k]
                        closest_triangle(leading_slice(face, 0), leading_slice(face, 1),
                                         leading_slice(face, 2), x, y)
                        u.store(x.load() - y.load())
                        distance = norm(u)
                        if distance < best:
                            best = distance
                            for k in cutlass.range_constexpr(3):
                                left[k] = y[k] if f < first_count else x[k]
                                right[k] = x[k] if f < first_count else y[k]
    if curved:
        _shape_segment(state, w, other, origin, sa, sb, p, q)
    candidate = cutlass.Float32(0)
    certified = gap > 0 and best <= gap + 4 * 2**-23 * max(norm(left), norm(right))
    for f in cutlass.range(0 if certified else first_count):
        start, fans = _face_fan(state, poly, f)
        for fi in cutlass.range(0 if certified else fans):
            _polygon_triangle(state, w, poly, start, fi, origin, face)
            if curved:
                if state.pose.shape[2] == 12:
                    Status[w, row, 0] = 3
                    affine_distance(state, Result, Status, w, row, other, cutlass.Int32(-1), Normals, face=face)
                    candidate = Result[w, row, 0]
                    if Status[w, row, 0] == 3:
                        unresolved = True
                        candidate = cutlass.Float32(3.402823466e38)
                    for k in cutlass.range_constexpr(3):
                        x[k] = Result[w, row, 4+k] - origin[k]
                        y[k] = Result[w, row, 1+k] - origin[k]
                else:
                    segment_triangle(p, q, leading_slice(face, 0), leading_slice(face, 1),
                                     leading_slice(face, 2), y, x)
                    direction.store(x.load() - y.load())
                    length = norm(direction)
                    radius = state.data[other, 12]
                    candidate = max(0., length - radius)
                    for k in cutlass.range_constexpr(3):
                        y[k] += radius * direction[k] / max(length, 1.e-30)
                # Adjacent faces can attain the same separation along a
                # cylinder generator. Prefer the smaller moment arm only
                # when both distances match the whole-solid certificate.
                take = candidate < best
                if state.shapes[other, 0] == 3 and gap > 0 and min(candidate, best) > 0:
                    u.store(y.load() - sa.load())
                    v.store(right.load() - sa.load())
                    if max(candidate, best) <= gap + 8 * 2**-23 * max(norm(u), norm(v)):
                        take = dot(u, u) < dot(v, v)
                if take:
                    best = candidate
                    left.store(x.load())
                    right.store(y.load())
                if cutlass.const_expr(Normals is not None):
                    # Adjacent faces may share the same closest vertex but
                    # only one dual direction may separate the full solids.
                    scale = max(norm(left), norm(right))
                    if (state.pose.shape[2] == 12 and candidate > 0 and best > gap
                            and candidate <= best + 64 * 2**-23 * scale and Status[w, row, 0] == 1):
                        for k in cutlass.range_constexpr(3):
                            direction[k] = -Normals[w, row, k]
                        lower = _plane_gap(state, w, poly, other, direction, origin, tri, u, v)
                        if lower > gap:
                            gap = lower
                            axis.store(direction.load())
                    # A matching support bound proves optimal distance.
                    # On a generator, also require the shortest possible
                    # moment arm: no component tangent to the support plane.
                    if state.pose.shape[2] == 12 and gap > 0 and best <= gap + 4 * 2**-23 * scale:
                        certified = cutlass.Boolean(True)
                        if state.shapes[other, 0] == 3:
                            u.store(right.load() - sa.load())
                            cross(u, axis, v)
                            certified = norm(v) <= 8 * 2**-23 * norm(u)
            else:
                for g in cutlass.range(_face_count(state, second)):
                    offset, pieces = _face_fan(state, second, g)
                    for gi in cutlass.range(pieces):
                        if second >= 0:
                            _polygon_triangle(state, w, second, offset, gi, origin, tri)
                        # A disjoint coordinate interval bounds every point pair.
                        # Retain ties and an FP32 margin for the exact feature solve.
                        bound = cutlass.Float32(0)
                        for k in cutlass.range_constexpr(3):
                            lo = min(face[0, k], min(face[1, k], face[2, k]))
                            hi = max(face[0, k], max(face[1, k], face[2, k]))
                            low = min(tri[0, k], min(tri[1, k], tri[2, k]))
                            high = max(tri[0, k], max(tri[1, k], tri[2, k]))
                            bound = max(bound, max(lo - high, low - hi))
                        if bound <= best * (1 + 8 * 2**-23):
                            candidate = triangle_simplex(face, tri, count, x, y)
                            if candidate < best:
                                best = candidate
                                left.store(x.load())
                                right.store(y.load())
    direction.store(left.load() - right.load())
    size = norm(direction)
    if size > 0:
        for k in cutlass.range_constexpr(3):
            direction[k] /= size
        lower = _plane_gap(state, w, poly, other, direction, origin, tri, sa, sb)
        if lower > gap:
            gap = lower
            axis.store(direction.load())
    # Recover a separating direction from the active feature when
    # cancellation in the rounded witnesses obscures a small gap.
    if gap <= 0 and size > 0 and other < 0:
        certificate, = local_arrays(1)
        certificate.store(left.load() - right.load())
        a, b, c = leading_slice(tri, 0), leading_slice(tri, 1), leading_slice(tri, 2)
        if count == 3:
            closest_triangle(a, b, c, left, x, bary=v)
            triangle_projection(left, a, b, c, v, certificate)
        elif count == 2:
            segment_witness(left, left, a, b, x, y, separation=certificate)
        length = norm(certificate)
        if length > 0:
            for k in cutlass.range_constexpr(3):
                certificate[k] /= length
            lower = _plane_gap(state, w, poly, other, certificate, origin, tri, sa, sb)
            if lower > gap:
                gap = lower
                axis.store(certificate.load())
    # When every boundary triangle is certified disjoint, a curved
    # solid with its center outside the polytope cannot be contained.
    separated = gap > 0 or (exterior and best > 0 and not unresolved)
    if separated and gap <= 0:
        axis.store(direction.load())
    # A separating plane excludes containment. Only the witness pair
    # determines the distance. An unsolved face may still improve it.
    if unresolved and best > gap + 64 * 2**-23 * max(norm(left), norm(right)):
        Result[w, row, 0] = 0.
        Status[w, row, 0], Status[w, row, 1] = 3, 0
    else:
        Result[w, row, 0] = size if separated else 0.
        Status[w, row, 0], Status[w, row, 1] = (1 if separated else 2), 1
    for k in cutlass.range_constexpr(3):
        Result[w, row, 1+k] = origin[k] + (right[k] if swap else left[k])
        Result[w, row, 4+k] = origin[k] + (left[k] if swap else right[k])
        if cutlass.const_expr(Normals is not None):
            Normals[w, row, k] = (-axis[k] if swap else axis[k])
    if cutlass.const_expr(canonical is not None):
        ids, weights = canonical[3], canonical[4]
        weights[0], weights[1], weights[2], weights[3] = 1., -1., 0., 0.
        if b_id < 0:
            mesh_weights(state.positions, w, ids, weights, right, origin)
            canonical_mesh_feature(canonical)
            canonical_edge_weights(state.positions, w, ids, weights, origin, right)


@cute.jit
def pair_distance(state, Result, Status, w, row, a_id, b_id, Normals=None, feature=None, canonical=None, mesh_support=True):
    Status[w, row, 0], Status[w, row, 1] = 3, 0
    for k in cutlass.range_constexpr(7):
        Result[w, row, k] = 0.0
    if cutlass.const_expr(Normals is not None):
        assert Normals is not None
        for k in cutlass.range_constexpr(3):
            Normals[w, row, k] = 0.0
    kind = state.shapes[a_id, 0]
    other = cutlass.Int32(-1)
    if b_id >= 0:
        other = state.shapes[b_id, 0]
    if state.pose.shape[2] != 12 and (kind == 3 or other == 3):
        if cutlass.const_expr(state.packed is not None):
            from enjade.contact.cylinder import pair_distance as cylinder_distance
            cylinder_distance(state, Result, Status, w, row, a_id, b_id, Normals, feature, canonical)
    elif kind == 1 and b_id < 0:
        _box_mesh_distance(state, Result, Status, w, row, a_id, b_id, Normals, feature, canonical, mesh_support)
    elif kind == 1 or kind == 4 or other == 1 or other == 4:
        if cutlass.const_expr(state.packed is not None):
            _polygon_distance(state, Result, Status, w, row, a_id, b_id, Normals, feature, canonical)
    elif state.pose.shape[2] == 12:
        from enjade.contact.affine_geometry import pair_distance as affine_distance
        affine_distance(state, Result, Status, w, row, a_id, b_id, Normals, feature, canonical, mesh_support)
    else:
        Shapes, Data, Triangles = (state.shapes, state.data, state.triangles)
        Q, Pose = state.positions, state.pose
        valid = cutlass.Boolean(False)
        if a_id >= 0:
            if Shapes[a_id, 0] == 0 or Shapes[a_id, 0] == 2:
                if b_id < 0:
                    valid = True
                else:
                    valid = Shapes[b_id, 0] == 0 or Shapes[b_id, 0] == 2
        if valid:
            origin, p0, p1, center, axis, left, right = local_arrays(7, (3,), cutlass.Float32)
            for k in cutlass.range_constexpr(3):
                origin[k] = Pose[w, Shapes[a_id, 1], k]
            _shape_segment(state, w, a_id, origin, center, axis, p0, p1)
            rb = cutlass.Float32(0)
            if b_id < 0:
                mesh = cute.make_rmem_tensor(cute.make_layout((3, 3)), cutlass.Float32)
                count = mesh_simplex(state, w, b_id, feature, origin, mesh)
                a, b, c = leading_slice(mesh, 0), leading_slice(mesh, 1), leading_slice(mesh, 2)
                if count == 1:
                    for k in cutlass.range_constexpr(3):
                        right[k] = a[k]
                    segment_witness(p0, p1, right, right, left, right)
                elif count == 2:
                    segment_witness(p0, p1, a, b, left, right)
                elif Shapes[a_id, 0] == 0:
                    closest_triangle(a, b, c, center, right)
                    for k in cutlass.range_constexpr(3):
                        left[k] = center[k]
                else:
                    segment_triangle(p0, p1, a, b, c, left, right)
            else:
                q0, q1 = local_arrays(2)
                _shape_segment(state, w, b_id, origin, center, axis, q0, q1)
                segment_witness(p0, p1, q0, q1, left, right, centered=True)
                rb = Data[b_id, 12]
            if cutlass.const_expr(canonical is not None):
                assert canonical is not None
                contact_ids, contact_weights = canonical[3], canonical[4]
                for h in cutlass.range_constexpr(4):
                    contact_weights[h] = 0.0
                contact_weights[0], contact_weights[1] = 1.0, -1.0
                if b_id < 0:
                    mesh_weights(Q, w, contact_ids, contact_weights, right, origin)
                    canonical_mesh_feature(canonical)
                    if contact_ids[3] < 0:
                        q0, q1 = local_arrays(2)
                        for k in cutlass.range_constexpr(3):
                            q0[k] = Q[w, contact_ids[1], k] - origin[k]
                            other = contact_ids[2] if contact_ids[2] >= 0 else contact_ids[1]
                            q1[k] = Q[w, other, k] - origin[k]
                        segment_witness(p0, p1, q0, q1, left, right)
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
                if b_id < 0:
                    canonical_edge_weights(Q, w, canonical[3], canonical[4], origin, right)


@cute.jit
def shape_direction(state, w, shape, normal):
    bound = cutlass.Float32(0)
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
        bound = cute.math.add(value, -64 * 2**-23 * magnitude, rounding=cute.math.RoundingMode.DOWN)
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
        bound = cute.math.add(value, -margin, rounding=cute.math.RoundingMode.DOWN)
    return bound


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
    shape_state = ShapeStateData.from_packed(I, F, Pose, motion=Motion)
    Shapes, Radii = shape_state.shapes, shape_state.radii
    origin, normal, query, point = local_arrays(4, (3,), cutlass.Float32)
    body = Shapes[shape, 1]
    for k in cutlass.range_constexpr(3):
        origin[k] = Pose[world, body, k]
    for axis in cutlass.range_constexpr(3):
        for side in cutlass.range_constexpr(2):
            for k in cutlass.range_constexpr(3):
                normal[k] = cutlass.Float32(k == axis) * (1 - 2 * side)
                query[k] = -normal[k]
            rigid_support(shape_state, world, shape, query, origin, point)
            motion = shape_direction(shape_state, world, shape, normal)
            pad = 64 * 2**-23 * max(1.0, abs(origin[axis]) + Radii[shape])
            sign = cutlass.Float32(1 - 2 * side)
            value = cute.math.add(
                sign * origin[axis], sign * point[axis], rounding=cute.math.RoundingMode.DOWN
            )
            value = cute.math.add(
                value, min(cutlass.Float32(0), motion), rounding=cute.math.RoundingMode.DOWN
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
    R, = local_arrays(1, (3, 3))
    pose_matrix(Pose, world, body, R, affine)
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
        local, = local_arrays(1, (3,), cutlass.Float32)
        body = I[I[Field.vertex_body] + vertex]
        for k in cutlass.range_constexpr(3):
            local[k] = State[plane, vertex, 4 + k, w]
        transform_point(Pose, w, body, local, point, affine)
        transform_point(Prior, w, body, local, previous, affine)


@cute.jit
def local_pair_radius(
    kind, left, right, I, Motion, world, margin, analytic=False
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
    return margin + a + b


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

@cute.jit
def contact_point(w, v, soft, dofs, trial, points, point, local):
    for k in cutlass.range_constexpr(3):
        point[k], local[k] = trial[w, v, k], 0.0
    if cutlass.const_expr(dofs == 12):
        if v >= soft:
            for k in cutlass.range_constexpr(3):
                local[k] = points[v - soft, k, w]


@cute.jit
def mesh_witness(w, v, soft, dofs, analytic, trial, points, pose, data, slot, corner, point, local):
    contact_point(w, v, soft, dofs, trial, points, point, local)
    if cutlass.const_expr(analytic):
        owner = cutlass.Int32(data[w, 16 + corner, slot]) - 1
        if owner >= 0:
            for k in cutlass.range_constexpr(3):
                local[k] = data[w, 20 + 3 * corner + k, slot]
            transform_point(pose, w, owner, local, point, dofs == 12)


@cute.jit
def plane_witness(w, v, soft, dofs, analytic, trial, points, pose, integers, state, p,
                  point, local, prior=None, previous=None):
    contact_point(w, v, soft, dofs, trial, points, point, local)
    if cutlass.const_expr(analytic):
        if v >= soft and state[p, v, 7, w] > 0:
            owner = integers[w, integers[w, Field.vertex_body] + v]
            for k in cutlass.range_constexpr(3):
                local[k] = state[p, v, 4 + k, w]
            transform_point(pose, w, owner, local, point, dofs == 12)
            if cutlass.const_expr(prior is not None):
                transform_point(prior, w, owner, local, previous, dofs == 12)
