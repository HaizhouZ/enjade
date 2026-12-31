"""Shared simplex distances and closest feature witnesses."""

from cutlass.base_dsl.typing import Constexpr
from cutlass.cute import Float, Integer, TensorSSA
from kCuteDSL.core import GMemRead, common_kernel
from kCuteDSL.dsl import cute, cutlass
from kCuteDSL.types import F32, I32, CuteTensorLike

from enjade.backend.math.common import cross, dot
from enjade.backend.math.spec import LocalTensor
from enjade.backend.views.common import leading_slice, local_arrays
from enjade.core.fields.spec import Field
from enjade.core.fields.spec import ShapeField as S
from enjade.core.geometry.features.common import feature_ids, reduce_key
from enjade.core.geometry.features.components import ShapeStateData
from enjade.core.layout.body_math.common import inverse_frame, pose_matrix

CanonicalFeature = tuple[
    GMemRead[I32], int | Integer, CuteTensorLike, CuteTensorLike, CuteTensorLike
]


@common_kernel
@cute.jit
def pair_fraction(
    ca: float | Float,
    cb: float | Float,
    gap: float | Float,
    previous_a: float | Float,
    previous_b: float | Float,
    gamma: float | Float,
) -> float | Float:
    closing = cute.math.add(
        max(-ca, 0.0), max(-cb, 0.0), rounding=cute.math.RoundingMode.UP
    )
    fraction = cutlass.Float32(1.0)
    if closing > 0:
        budget = cute.math.mul(gamma, gap, rounding=cute.math.RoundingMode.DOWN)
        budget = cute.math.fma(
            max(ca, 0.0), previous_a, budget, rounding=cute.math.RoundingMode.DOWN
        )
        budget = cute.math.fma(
            max(cb, 0.0), previous_b, budget, rounding=cute.math.RoundingMode.DOWN
        )
        if budget < closing:
            fraction = max(
                0.0,
                cute.math.div(budget, closing, rounding=cute.math.RoundingMode.DOWN),
            )
    return fraction


@common_kernel
@cute.jit
def vertex_witness(
    point: CuteTensorLike | TensorSSA,
    corner: int | Integer,
    out: CuteTensorLike,
    bary: CuteTensorLike | None,
) -> None:
    if cutlass.const_expr(bary is not None):
        assert bary is not None
        for k in cutlass.range_constexpr(3):
            bary[k] = cutlass.Float32(k == corner)
    for k in cutlass.range_constexpr(3):
        out[k] = point[k]


@common_kernel
@cute.jit
def edge_witness(
    a: CuteTensorLike | TensorSSA,
    b: CuteTensorLike | TensorSSA,
    i: int | Integer,
    j: int | Integer,
    fraction: float | Float,
    out: CuteTensorLike,
    bary: CuteTensorLike | None,
) -> None:
    if cutlass.const_expr(bary is not None):
        assert bary is not None
        bary[i], bary[j], bary[3 - i - j] = 1.0 - fraction, fraction, 0.0
    for k in cutlass.range_constexpr(3):
        out[k] = a[k] + (b[k] - a[k]) * fraction


@common_kernel
@cute.jit
def _delta(
    a: CuteTensorLike | TensorSSA,
    b: CuteTensorLike | TensorSSA,
    dtype: type[Float] = cutlass.Float32,
) -> LocalTensor:
    (out,) = local_arrays(1, (3,), dtype)
    for k in cutlass.range_constexpr(3):
        out[k] = a[k] - b[k]
    return out


@common_kernel
@cute.jit
def closest_triangle(
    a: CuteTensorLike | TensorSSA,
    b: CuteTensorLike | TensorSSA,
    c: CuteTensorLike | TensorSSA,
    p: CuteTensorLike | TensorSSA,
    out: CuteTensorLike,
    dtype: type[Float] = cutlass.Float32,
    bary: CuteTensorLike | None = None,
) -> None:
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


@common_kernel
@cute.jit
def clamp(x: float | Float, lo: float | Float, hi: float | Float) -> float | Float:
    return min(max(x, lo), hi)


@common_kernel
@cute.jit
def norm(a: CuteTensorLike | TensorSSA) -> float | Float:
    return cute.math.sqrt(dot(a, a))


@common_kernel
@cute.jit
def unit(a: CuteTensorLike | TensorSSA, out: CuteTensorLike) -> None:
    length = cutlass.Float32(norm(a))
    for k in cutlass.range_constexpr(3):
        out[k] = a[k] * (1.0 / length) if length > 0 else 0.0


@common_kernel
@cute.jit
def diff_product(
    a: float | Float, b: float | Float, c: float | Float, d: float | Float
) -> float | Float:
    # Keep the separately rounded product and both original fused operations.
    cd = cutlass.Float32(c * d)
    err = cutlass.Float32(cute.math.fma(-c, d, cd))
    return cute.math.fma(a, b, -cd) + err


@common_kernel
@cute.jit
def _cross_component(
    u: CuteTensorLike | TensorSSA, v: CuteTensorLike | TensorSSA, k: Constexpr[int]
) -> float | Float:
    a, b = (k + 1) % 3, (k + 2) % 3
    return diff_product(u[a], v[b], u[b], v[a])


@common_kernel
@cute.jit
def separating_edge_normal(
    points: CuteTensorLike, normal: CuteTensorLike, valid: CuteTensorLike
) -> None:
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
        axis[k] = (
            _cross_component(hi1, hi2, k)
            + (hi1[a] * lo2[b] + lo1[a] * hi2[b])
            - (hi1[b] * lo2[a] + lo1[b] * hi2[a])
        )
        squared = cute.math.fma(axis[k], axis[k], squared)
        direction = cute.math.fma(axis[k], points[0, k] - points[2, k], direction)
    valid[0] = squared > 0 and cute.math.isfinite(squared) and direction != 0
    if valid[0]:
        length = cute.math.sqrt(squared)
        for k in cutlass.range_constexpr(3):
            normal[k] = axis[k] / length if direction > 0 else -axis[k] / length
            valid[0] = valid[0] and cute.math.isfinite(normal[k])
        for h in cutlass.range_constexpr(4):
            value = cutlass.Float32(0)
            for k in cutlass.range_constexpr(3):
                value = cute.math.fma(
                    normal[k],
                    points[h // 2, k],
                    value,
                    rounding=cute.math.RoundingMode.DOWN,
                )
                value = cute.math.fma(
                    -normal[k],
                    points[2 + h % 2, k],
                    value,
                    rounding=cute.math.RoundingMode.DOWN,
                )
            valid[0] = valid[0] and value > 0


@common_kernel
@cute.jit
def edge_separation(
    edge: CuteTensorLike, offset: CuteTensorLike | TensorSSA, out: CuteTensorLike
) -> None:
    """Point-to-line separation without subtracting nearly equal closest points."""
    (cross_value,) = local_arrays(1, (3,), cutlass.Float32)
    squared = cutlass.Float32(0)
    for k in cutlass.range_constexpr(3):
        cross_value[k] = _cross_component(offset, edge, k)
        squared = cute.math.fma(edge[k], edge[k], squared)
    if squared > 0:
        for k in cutlass.range_constexpr(3):
            out[k] = _cross_component(edge, cross_value, k) / squared


@common_kernel
@cute.jit
def interior_separation(
    u: CuteTensorLike | TensorSSA,
    v: CuteTensorLike | TensorSSA,
    offset: CuteTensorLike,
    out: CuteTensorLike,
) -> None:
    """Project onto the feature normal without subtracting near-coincident points."""
    (normal,) = local_arrays(1, (3,), cutlass.Float32)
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


@common_kernel
@cute.jit
def edge_st(
    p1: CuteTensorLike | TensorSSA,
    q1: CuteTensorLike | TensorSSA,
    p2: CuteTensorLike | TensorSSA,
    q2: CuteTensorLike | TensorSSA,
    out: CuteTensorLike,
    epsilon: float | Float | None = None,
    dtype: type[Float] = cutlass.Float32,
) -> None:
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


@common_kernel
@cute.jit
def robust_normal(
    a: LocalTensor, b: LocalTensor, c: LocalTensor, d: LocalTensor, out: LocalTensor
) -> None:
    """Try the edge cross product, midpoint offset, then coordinate axes."""
    v, w = _delta(b, a), _delta(d, c)
    axis, candidate = local_arrays(2)
    for idx in cutlass.range_constexpr(2):
        edge = v if cutlass.const_expr(idx == 0) else w
        length = norm(edge)
        if length > 1e-6:
            edge.store(edge.load() * (1.0 / length))
        else:
            edge.fill(0.0)
    cross(v, w, candidate)
    if norm(candidate) > 1e-6:
        unit(candidate, out)
    else:
        out.fill(0.0)
        out[0] = 1.0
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
                            axis.fill(0.0)
                    else:
                        axis.fill(0.0)
                        for k in cutlass.range_constexpr(3):
                            axis[k] = cutlass.Float32(
                                k
                                == (
                                    cutlass.Int32(abs(v[0]) > 0.9)
                                    if attempt == 1
                                    else 2
                                )
                            )
                    cross(v, axis, candidate)
                    found = norm(candidate) > 1e-6
                    if found:
                        unit(candidate, out)


@common_kernel
@cute.jit
def project_pair(
    I: GMemRead[I32],
    F: GMemRead[F32],
    ids: CuteTensorLike,
    normal: CuteTensorLike,
    a: int | Integer,
    b: int | Integer,
    thickness: float | Float,
) -> tuple[float | Float, float | Float]:
    u, v = (ids[a], ids[b])
    distance = cutlass.Float32(0)
    if cutlass.const_expr(thickness):
        offset = I.load(Field.collision_thickness)
        distance = -F.load(offset + u) - F.load(offset + v)
    scale = F.load(I.load(Field.length_scale))
    for k in cutlass.range_constexpr(3):
        x = F.load(I.load(Field.reference) + 3 * u + k)
        y = F.load(I.load(Field.reference) + 3 * v + k)
        scale = max(scale, max(abs(x), abs(y)))
        distance = cute.math.fma(
            normal[k], x, distance, rounding=cute.math.RoundingMode.DOWN
        )
        distance = cute.math.fma(
            -normal[k], y, distance, rounding=cute.math.RoundingMode.DOWN
        )
    return (distance, scale)


@common_kernel
@cute.jit
def mesh_ids(
    I: GMemRead[I32],
    kind: int | Integer,
    left: int | Integer,
    right: int | Integer,
    ids: CuteTensorLike,
) -> None:
    if kind == 0:
        ids[0] = left
        for h in cutlass.range_constexpr(3):
            ids[h + 1] = I.load(I.load(Field.surface_tri_indices) + right * 3 + h)
    else:
        for h in cutlass.range_constexpr(2):
            ids[h] = I.load(I.load(Field.surface_edge_indices) + left * 4 + h + 2)
            ids[h + 2] = I.load(I.load(Field.surface_edge_indices) + right * 4 + h + 2)


@common_kernel
@cute.jit
def pair_geometry(
    kind: int | Integer,
    x: CuteTensorLike,
    weights: CuteTensorLike,
    normal: CuteTensorLike,
    distance: CuteTensorLike,
    epsilon: float | Float | None = None,
) -> None:
    """Shared closest features; physical geometry stays centered and unnormalized.

    DAT supplies its own degeneracy tolerance and preserves its original
    world-coordinate projection and distance rounding.
    """
    a, b, c, d, point, bary = local_arrays(6)
    (st,) = local_arrays(1, (2,))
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


@common_kernel
@cute.jit
def projected_gap(kind: int | Integer, values: CuteTensorLike) -> float | Float:
    gap = cutlass.Float32(0)
    a, b, c, d = values[0], values[1], values[2], values[3]
    if kind == 0:
        gap = max(a - max(b, max(c, d)), min(b, min(c, d)) - a)
    else:
        gap = max(min(a, b) - max(c, d), min(c, d) - max(a, b))
    return gap


@common_kernel
@cute.jit
def rigid_support(
    state: ShapeStateData,
    w: int | Integer,
    shape: int | Integer,
    d: CuteTensorLike,
    origin: CuteTensorLike,
    out: CuteTensorLike,
    *,
    centered: Constexpr[bool] = False,
) -> None:
    Shapes, Data, Vertices = (state.shapes, state.data, state.vertices)
    Pose = state.pose
    body = Shapes.load(shape, 1)
    kind = Shapes.load(shape, 0)
    rotation = cute.make_rmem_tensor(cute.make_layout((3, 3)), cutlass.Float32)
    body_d, local_d, point, local = local_arrays(4, (3,), cutlass.Float32)
    pose_matrix(Pose, w, body, rotation, state.pose_extent)
    for k in cutlass.range_constexpr(3):
        body_d[k] = 0.0
        for j in cutlass.range_constexpr(3):
            body_d[k] += rotation[j, k] * d[j]
    for k in cutlass.range_constexpr(3):
        local_d[k] = 0.0
        for j in cutlass.range_constexpr(3):
            local_d[k] += Data.load(shape, 3 + 3 * j + k) * body_d[j]
    if kind == 4:
        if cutlass.const_expr(Vertices is not None):
            assert Vertices is not None
            best = cutlass.Float32(-3.402823466e38)
            for j in cutlass.range(Shapes.load(shape, 3)):
                vertex = Shapes.load(shape, 2) + j
                value = cutlass.Float32(0)
                for k in cutlass.range_constexpr(3):
                    value += Vertices.load(vertex, k) * local_d[k]
                if value > best:
                    best = value
                    for k in cutlass.range_constexpr(3):
                        point[k] = Vertices.load(vertex, k)
    elif kind == 1:
        for k in cutlass.range_constexpr(3):
            point[k] = (
                Data.load(shape, 12 + k)
                if local_d[k] >= 0
                else -Data.load(shape, 12 + k)
            )
    elif kind == 3:
        length = cute.math.sqrt(local_d[0] * local_d[0] + local_d[1] * local_d[1])
        for k in cutlass.range_constexpr(2):
            point[k] = (
                Data.load(shape, 12) * local_d[k] / max(length, 1e-30)
                if length > 0
                else 0.0
            )
        point[2] = (
            0.0
            if cutlass.const_expr(centered)
            else (Data.load(shape, 13) if local_d[2] >= 0 else -Data.load(shape, 13))
        )
    else:
        spherical_length = cute.math.sqrt(dot(local_d, local_d))
        for k in cutlass.range_constexpr(3):
            point[k] = (
                Data.load(shape, 12) * local_d[k] / max(spherical_length, 1e-30)
                if spherical_length > 0
                else (Data.load(shape, 12) if k == 0 else 0.0)
            )
        if kind == 2:
            point[2] += (
                Data.load(shape, 13) if local_d[2] >= 0 else -Data.load(shape, 13)
            )
    for k in cutlass.range_constexpr(3):
        local[k] = Data.load(shape, k)
        for j in cutlass.range_constexpr(3):
            local[k] += Data.load(shape, 3 + 3 * k + j) * point[j]
    for k in cutlass.range_constexpr(3):
        out[k] = Pose.load((w, body, k)) - origin[k]
        for j in cutlass.range_constexpr(3):
            out[k] += rotation[k, j] * local[j]


@common_kernel
@cute.jit
def shape_axis(
    state: ShapeStateData,
    w: int | Integer,
    shape: int | Integer,
    origin: CuteTensorLike,
    center: CuteTensorLike,
    axis: CuteTensorLike,
) -> None:
    Shapes, Data, Pose = state.shapes, state.data, state.pose
    body = Shapes.load(shape, 1)
    R = cute.make_rmem_tensor(cute.make_layout((3, 3)), cutlass.Float32)
    pose_matrix(Pose, w, body, R, state.pose_extent)
    for k in cutlass.range_constexpr(3):
        center[k] = Pose.load((w, body, k)) - origin[k]
        axis[k] = 0.0
        for j in cutlass.range_constexpr(3):
            center[k] += R[k, j] * Data.load(shape, j)
            axis[k] += R[k, j] * Data.load(shape, 5 + 3 * j)


@common_kernel
@cute.jit
def segment_projection(
    p0: CuteTensorLike,
    p1: CuteTensorLike,
    q0: CuteTensorLike,
    q1: CuteTensorLike,
    st: CuteTensorLike,
    separation: CuteTensorLike,
) -> None:
    """Refine the signed separation on the active line or skew edge pair."""
    if st[0] > 0 and st[0] < 1:
        u = _delta(p1, p0)
        if st[1] > 0 and st[1] < 1:
            interior_separation(u, _delta(q1, q0), _delta(p0, q0), separation)
        else:
            (offset,) = local_arrays(1)
            for k in cutlass.range_constexpr(3):
                offset[k] = p0[k] - (q0[k] if st[1] == 0 else q1[k])
            edge_separation(u, offset, separation)
    elif st[1] > 0 and st[1] < 1:
        (offset,) = local_arrays(1)
        for k in cutlass.range_constexpr(3):
            offset[k] = (p0[k] if st[0] == 0 else p1[k]) - q0[k]
        edge_separation(_delta(q1, q0), offset, separation)


@common_kernel
@cute.jit
def triangle_projection(
    point: CuteTensorLike,
    a: CuteTensorLike,
    b: CuteTensorLike,
    c: CuteTensorLike,
    bary: CuteTensorLike,
    separation: CuteTensorLike,
) -> None:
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


@common_kernel
@cute.jit
def segment_witness(
    p0: CuteTensorLike,
    p1: CuteTensorLike,
    q0: CuteTensorLike,
    q1: CuteTensorLike,
    left: LocalTensor,
    right: LocalTensor,
    centered: bool = False,
    separation: LocalTensor | None = None,
) -> None:
    (st,) = local_arrays(1, (2,), cutlass.Float32)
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


@common_kernel
@cute.jit
def segment_triangle(
    p0: CuteTensorLike,
    p1: CuteTensorLike,
    a: CuteTensorLike,
    b: CuteTensorLike,
    c: CuteTensorLike,
    left: LocalTensor,
    right: LocalTensor,
    separation: CuteTensorLike | None = None,
) -> None:
    best = cutlass.Float32(3.402823466e38)
    x, y, bary = local_arrays(3, (3,), cutlass.Float32)
    edge0, edge1 = local_arrays(2, (3,), cutlass.Float32)
    (delta,) = local_arrays(1)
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
                    assert separation is not None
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
                    assert separation is not None
                    separation[k] = 0.0


@common_kernel
@cute.jit
def mesh_simplex(
    state: ShapeStateData,
    w: int | Integer,
    b_id: int | Integer,
    feature: CuteTensorLike | None,
    origin: CuteTensorLike,
    points: CuteTensorLike,
) -> int | Integer:
    """Decode a vertex, edge, or face. Repeat the last vertex for lower-dimensional features."""
    triangle = -1 - b_id
    count = cutlass.Int32(3)
    if cutlass.const_expr(feature is not None):
        assert feature is not None
        count = 1 if feature[2] < 0 else (2 if feature[3] < 0 else 3)
    elif triangle >= state.triangle_count:
        count = 1
    for h in cutlass.range_constexpr(3):
        v = cutlass.Int32(0)
        if cutlass.const_expr(feature is not None):
            assert feature is not None
            v = feature[1 + min(h, count - 1)]
        elif count == 1:
            v = triangle - state.triangle_count
        else:
            assert state.triangles is not None
            v = state.triangles.load(triangle, h)
        for k in cutlass.range_constexpr(3):
            assert state.positions is not None
            points[h, k] = state.positions.load((w, v, k)) - origin[k]
    return count


@common_kernel
@cute.jit
def mesh_weights(
    Q: GMemRead[F32],
    w: int | Integer,
    ids: CuteTensorLike,
    weights: CuteTensorLike,
    witness: CuteTensorLike,
    origin: CuteTensorLike | None = None,
) -> None:
    """Project a world or origin-relative witness onto a mesh face or edge."""
    if ids[2] >= 0:
        a, b, c, target, closest, bary = local_arrays(6)
        for k in cutlass.range_constexpr(3):
            base = Q.load((w, ids[1], k))
            a[k] = 0.0
            b[k] = Q.load((w, ids[2], k)) - base
            if cutlass.const_expr(origin is None):
                target[k] = witness[k] - base
            else:
                assert origin is not None
                target[k] = cutlass.Float32(origin[k] + witness[k]) - base
        if ids[3] >= 0:
            for k in cutlass.range_constexpr(3):
                c[k] = Q.load((w, ids[3], k)) - Q.load((w, ids[1], k))
            closest_triangle(a, b, c, target, closest, bary=bary)
            for h in cutlass.range_constexpr(3):
                weights[1 + h] = -bary[h]
        else:
            t = min(1.0, max(0.0, dot(b, target) / max(dot(b, b), 1e-30)))
            weights[1], weights[2] = (-(1 - t), -t)


@common_kernel
@cute.jit
def canonical_mesh_feature(canonical: CanonicalFeature) -> None:
    integers, world, key, ids, weights = canonical
    reduce_key(world, key, ids, weights, source_integers=integers)
    feature_ids(
        world,
        key[0],
        key[1],
        ids,
        analytic=True,
        source_integers=integers,
    )


@common_kernel
@cute.jit
def canonical_edge_weights(
    Q: GMemRead[F32],
    w: int | Integer,
    ids: CuteTensorLike,
    weights: CuteTensorLike,
    origin: CuteTensorLike,
    target: CuteTensorLike,
) -> None:
    if ids[3] < 0:
        weights[1], weights[2], weights[3] = (-1.0, 0.0, 0.0)
        mesh_weights(Q, w, ids, weights, target, origin)


@common_kernel
@cute.jit
def shape_segment(
    state: ShapeStateData,
    w: int | Integer,
    shape: int | Integer,
    origin: CuteTensorLike,
    center: CuteTensorLike,
    axis: CuteTensorLike,
    start: CuteTensorLike,
    end: CuteTensorLike,
) -> None:
    shape_axis(state, w, shape, origin, center, axis)
    half = state.data.load(shape, 13) if state.shapes.load(shape, 0) == 2 else 0.0
    for k in cutlass.range_constexpr(3):
        start[k] = center[k] - half * axis[k]
        end[k] = center[k] + half * axis[k]


@common_kernel
@cute.jit
def _closest_box_edges(
    axes: CuteTensorLike,
    extent: CuteTensorLike,
    mesh: CuteTensorLike,
    count: int | Integer,
    best: float | Float,
    left: LocalTensor,
    right: LocalTensor,
    separation: CuteTensorLike,
    repair: Constexpr[bool],
) -> float | Float:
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
            segment_triangle(
                p,
                q,
                a,
                b,
                c,
                x,
                y,
                separation=delta if cutlass.const_expr(repair) else None,
            )
        else:
            segment_witness(
                p,
                q,
                a,
                b,
                x,
                y,
                separation=delta if cutlass.const_expr(repair) else None,
            )
        if cutlass.const_expr(not repair):
            delta.store(x.load() - y.load())
        square = dot(delta, delta)
        if square < best:
            best = square
            for k in cutlass.range_constexpr(3):
                left[k], right[k] = cutlass.Float32(x[k]), cutlass.Float32(y[k])
                separation[k] = cutlass.Float32(delta[k])
    return best


@common_kernel
@cute.jit
def box_mesh_distance(
    state: ShapeStateData,
    Result: CuteTensorLike,
    Status: CuteTensorLike,
    w: int | Integer,
    row: int | Integer,
    shape: int | Integer,
    target: int | Integer,
    Normals: CuteTensorLike | None,
    feature: CuteTensorLike | None,
    canonical: CanonicalFeature | None,
    mesh_support: bool,
) -> None:
    """Closest witnesses on a transformed solid box and a mesh simplex."""
    data, pose = state.data, state.pose
    body = state.shapes.load(shape, 1)
    center, extent, left, right, x, y, separation = local_arrays(7)
    frame = cute.make_rmem_tensor(cute.make_layout((3, 3)), cutlass.Float32)
    axes = cute.make_rmem_tensor(cute.make_layout((3, 3)), cutlass.Float32)
    dual = cute.make_rmem_tensor(cute.make_layout((3, 3)), cutlass.Float32)
    mesh = cute.make_rmem_tensor(cute.make_layout((3, 3)), cutlass.Float32)
    pose_matrix(pose, w, body, frame, state.pose_extent)
    for i in cutlass.range_constexpr(3):
        center[i] = pose.load((w, body, i))
        extent[i] = data.load(shape, 12 + i)
        left[i], right[i], separation[i] = 0.0, 0.0, 0.0
        for j in cutlass.range_constexpr(3):
            center[i] += frame[i, j] * data.load(shape, j)
            axes[i, j] = 0.0
            for k in cutlass.range_constexpr(3):
                axes[i, j] += frame[i, k] * data.load(shape, 3 + 3 * k + j)
    (valid,) = local_arrays(1, (1,), cutlass.Int32)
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
                (v,) = local_arrays(1)
                for k in cutlass.range_constexpr(3):
                    v[k] = x[k] - (factor if start > 0 else -factor) * normal[k]
                u, z = (j + 1) % 3, (j + 2) % 3
                if (
                    square < best
                    and abs(dot(leading_slice(dual, u), v)) <= extent[u]
                    and abs(dot(leading_slice(dual, z), v)) <= extent[z]
                ):
                    best = square
                    for k in cutlass.range_constexpr(3):
                        left[k], right[k] = v[k], x[k]
                        # Subtracting rounded witnesses at micron gaps tilts
                        # the normal enough to invalidate the support plane.
                        separation[k] = (-factor if start > 0 else factor) * normal[k]
        overlap = overlap or lo <= hi
    # All remaining closest pairs touch a box edge. This also detects a
    # large triangle slicing the box with all three triangle edges outside.
    best = _closest_box_edges(
        axes, extent, mesh, count, best, left, right, separation, False
    )
    if cutlass.const_expr(mesh_support):
        overlap_active = not overlap and best > 0
        if overlap_active:
            # The projection along the unnormalized witness vector must equal
            # its squared length for a closest pair. Only refine an uncertified
            # edge result. Keep the original DAT acceptance test downstream.
            lower = -max(
                dot(separation, a), max(dot(separation, b), dot(separation, c))
            )
            for j in cutlass.range_constexpr(3):
                axis_dot = cutlass.Float32(0)
                for k in cutlass.range_constexpr(3):
                    axis_dot += axes[k, j] * separation[k]
                lower -= abs(axis_dot) * extent[j]
            scale = max(extent[0], max(extent[1], extent[2]))
            if best - lower > 32 * 2**-23 * scale * cute.math.sqrt(best):
                best = _closest_box_edges(
                    axes,
                    extent,
                    mesh,
                    count,
                    cutlass.Float32(3.402823466e38),
                    left,
                    right,
                    separation,
                    True,
                )
    if valid[0] != 0 and best < 3.402823466e38:
        separate = not overlap and best > 0
        distance = cute.math.sqrt(best)
        Status[w, row, 0], Status[w, row, 1] = (1 if separate else 2), 1
        Result[w, row, 0] = distance if separate else 0.0
        for k in cutlass.range_constexpr(3):
            Result[w, row, 1 + k] = center[k] + left[k]
            Result[w, row, 4 + k] = center[k] + right[k]
            if cutlass.const_expr(Normals is not None):
                assert Normals is not None
                Normals[w, row, k] = separation[k] / distance if separate else 0.0
        if cutlass.const_expr(canonical is not None):
            assert canonical is not None
            ids, weights = canonical[3], canonical[4]
            weights[0], weights[1], weights[2], weights[3] = 1.0, -1.0, 0.0, 0.0
            assert state.positions is not None
            mesh_weights(state.positions, w, ids, weights, right, center)
            canonical_mesh_feature(canonical)
            canonical_edge_weights(state.positions, w, ids, weights, center, right)


@common_kernel
@cute.jit
def triangle_simplex(
    face: CuteTensorLike,
    tri: CuteTensorLike,
    count: int | Integer,
    left: LocalTensor,
    right: LocalTensor,
) -> float | Float:
    """Boundary witnesses. The caller certifies separation on the full features."""
    x, y, axis = local_arrays(3)
    best = cutlass.Float32(3.402823466e38)
    for edge in cutlass.range(6 if count == 3 else 1):
        if edge < 3:
            segment_triangle(
                leading_slice(tri, edge),
                leading_slice(tri, (edge + 1) % 3),
                leading_slice(face, 0),
                leading_slice(face, 1),
                leading_slice(face, 2),
                y,
                x,
            )
        else:
            segment_triangle(
                leading_slice(face, edge - 3),
                leading_slice(face, (edge + 1) % 3),
                leading_slice(tri, 0),
                leading_slice(tri, 1),
                leading_slice(tri, 2),
                x,
                y,
            )
        axis.store(x.load() - y.load())
        gap = norm(axis)
        if gap < best:
            best = gap
            left.store(x.load())
            right.store(y.load())
    return best


@common_kernel
@cute.jit
def face_count(state: ShapeStateData, shape: int | Integer) -> int | Integer:
    assert state.packed is not None
    I = state.packed[0]
    count = cutlass.Int32(1)
    if shape >= 0:
        count = I.load(I.load(I.load(Field.shape_geometry) + S.ranges) + 2 * shape + 1)
    return count


@common_kernel
@cute.jit
def face_fan(
    state: ShapeStateData, shape: int | Integer, face: int | Integer
) -> tuple[int | Integer, int | Integer]:
    assert state.packed is not None
    I = state.packed[0]
    first, count = cutlass.Int32(0), cutlass.Int32(1)
    if shape >= 0:
        meta = I.load(Field.shape_geometry)
        base = I.load(meta + S.faces) + 2 * (
            I.load(I.load(meta + S.ranges) + 2 * shape) + face
        )
        first, count = I.load(meta + S.corners) + I.load(base), I.load(base + 1) - 2
    return first, count


@common_kernel
@cute.jit
def polygon_triangle(
    state: ShapeStateData,
    w: int | Integer,
    shape: int | Integer,
    first: int | Integer,
    fan: int | Integer,
    origin: CuteTensorLike,
    tri: CuteTensorLike,
) -> None:
    assert state.packed is not None
    I, F = state.packed
    body = state.shapes.load(shape, 1)
    (frame,) = local_arrays(1, (3, 3))
    pose_matrix(
        state.pose,
        w,
        body,
        frame,
        state.pose_extent,
    )
    for h in cutlass.range_constexpr(3):
        v = I.load(first + (0 if h == 0 else fan + h))
        base = I.load(I.load(Field.shape_geometry) + S.polygon_points) + 3 * v
        for k in cutlass.range_constexpr(3):
            value = state.pose.load((w, body, k)) - origin[k]
            for j in cutlass.range_constexpr(3):
                value += frame[k, j] * F.load(base + j)
            tri[h, k] = value
