"""Closest features of a rigid finite cylinder. All distances use primal witnesses."""

from cutlass.cute import Boolean, Float, Integer, TensorSSA
from kCuteDSL.core import common_kernel
from kCuteDSL.dsl import cute
from kCuteDSL.dsl import cutlass as c
from kCuteDSL.types import CuteTensorLike

from enjade.backend.math.common import cross, dot
from enjade.backend.math.spec import LocalTensor
from enjade.backend.views.common import leading_slice, local_arrays
from enjade.core.geometry.features.components import (
    ShapeStateData,
)
from enjade.core.geometry.simplex.common import (
    CanonicalFeature,
    canonical_edge_weights,
    canonical_mesh_feature,
    face_count,
    face_fan,
    mesh_simplex,
    mesh_weights,
    polygon_triangle,
    shape_axis,
)

D = c.Float64
# Poses and mesh vertices enter in FP32, before local FP64 arithmetic.
FRAME_EPS = 8 * 2**-23


@common_kernel
@cute.jit
def _length(v: CuteTensorLike | TensorSSA) -> float | Float:
    return cute.math.sqrt(dot(v, v))


@common_kernel
@cute.jit
def _unit(v: CuteTensorLike) -> None:
    scale = cute.math.rsqrt(max(dot(v, v), D(1.0e-60)))
    for k in c.range_constexpr(3):
        v[k] *= scale


@common_kernel
@cute.jit
def _point(
    point: CuteTensorLike,
    axis: CuteTensorLike,
    radius: float | Float,
    half: float | Float,
    out: CuteTensorLike,
) -> None:
    """Orthogonal clamp to the disk times the height interval."""
    z = dot(point, axis)
    (radial,) = local_arrays(1, (3,), D)
    for k in c.range_constexpr(3):
        radial[k] = point[k] - z * axis[k]
    factor = min(D(1), radius * cute.math.rsqrt(max(dot(radial, radial), D(1.0e-60))))
    h = min(half, max(-half, z))
    for k in c.range_constexpr(3):
        out[k] = factor * radial[k] + h * axis[k]


@common_kernel
@cute.jit
def _slope(
    axial: float | Float,
    radial: float | Float,
    rho2: float | Float,
    radius: float | Float,
) -> float | Float:
    # Only the sign matters. Compare (axial + radial)*rho to radial*r
    # through the increasing map x -> x*abs(x), without a sqrt or divide.
    total = axial + radial
    return (
        total * abs(total) * rho2 - radial * abs(radial) * radius * radius
        if rho2 > radius * radius
        else axial
    )


@common_kernel
@cute.jit
def _segment(
    a: CuteTensorLike,
    b: CuteTensorLike,
    axis: CuteTensorLike,
    radius: float | Float,
    half: float | Float,
    left: LocalTensor,
    right: LocalTensor,
    skin: float | Float = 0.0,
) -> None:
    # Squared distance along a segment is convex. The cap and side
    # derivatives are linear; the rim couples the two with a square root.
    p, v = local_arrays(2, (3,), D)
    za, dz = dot(a, axis), dot(b, axis) - dot(a, axis)
    for k in c.range_constexpr(3):
        p[k] = a[k] - za * axis[k]
        v[k] = b[k] - a[k] - dz * axis[k]
    vv, pv, pp = dot(v, v), dot(p, v), dot(p, p)
    lo, hi, t = D(0), D(1), D(0)
    zb = za + dz
    # A parallel segment has an interval of equally close heights.
    # Use its midpoint to avoid making torque depend on vertex order.
    flat = dz * dz <= FRAME_EPS * FRAME_EPS * vv and vv > 0
    # Only resolve a near tie by symmetry when the entire interval
    # stays outside. Otherwise even an ulp of tilt can cross the surface.
    flat = flat and (min(za, zb) > half + skin or max(za, zb) < -half - skin or dz == 0)
    # Drop the nonnegative quadratic term to bound the entire radial span.
    outside = pp + 2 * min(D(0), pv) > (radius + skin) * (radius + skin)
    if vv <= FRAME_EPS * FRAME_EPS * dz * dz and dz != 0 and (vv == 0 or outside):
        start = min(half, max(-half, za))
        end = min(half, max(-half, zb))
        t = min(D(1), max(D(0), ((start + end) * 0.5 - za) / dz))
    elif flat:
        # Clip the edge against the cap disk. The midpoint of the clipped
        # chord is invariant under endpoint reversal, including partial spans.
        mid = -pv / vv
        span = cute.math.sqrt(max(D(0), (radius * radius - pp - mid * pv) / vv))
        t = 0.5 * (min(D(1), max(D(0), mid - span)) + min(D(1), max(D(0), mid + span)))
    elif _slope(dz * (za - min(half, max(-half, za))), pv, pp, radius) < 0:
        t = D(1)
        if (
            _slope(
                dz * (zb - min(half, max(-half, zb))), pv + vv, pp + 2 * pv + vv, radius
            )
            > 0
        ):
            for _ in c.range(32, unroll=4):
                t = (lo + hi) * 0.5
                z = za + t * dz
                rho2 = pp + t * (2 * pv + t * vv)
                slope = _slope(
                    dz * (z - min(half, max(-half, z))), pv + t * vv, rho2, radius
                )
                lo = t if slope < 0 else lo
                hi = t if slope > 0 else hi
    for k in c.range_constexpr(3):
        right[k] = a[k] + t * (b[k] - a[k])
    _point(right, axis, radius, half, left)


@common_kernel
@cute.jit
def _keep(
    x: LocalTensor,
    y: LocalTensor,
    left: LocalTensor,
    right: LocalTensor,
    best: float | Float,
) -> float | Float:
    (d,) = local_arrays(1, (3,), D)
    d.store(x.load() - y.load())
    square = dot(d, d)
    if square < best or (square == best and dot(x, x) < dot(left, left)):
        left.store(x.load())
        right.store(y.load())
        best = square
    return best


@common_kernel
@cute.jit
def _triangle(
    tri: CuteTensorLike,
    count: int | Integer,
    solid: bool | Boolean,
    axis: CuteTensorLike,
    radius: float | Float,
    half: float | Float,
    left: LocalTensor,
    right: LocalTensor,
    best: float | Float,
) -> tuple[float | Float, bool | Boolean]:
    a, b, d = leading_slice(tri, 0), leading_slice(tri, 1), leading_slice(tri, 2)
    u, v, normal, x, y = local_arrays(5, (3,), D)
    u.store(b.load() - a.load())
    v.store(d.load() - a.load())
    cross(u, v, normal)
    outside = dot(normal, a) < 0
    edges = 7 if count == 3 else 1
    # A closest point on a convex solid belongs to a face visible from
    # the cylinder center. Open mesh triangles are always two-sided.
    if solid and not outside:
        edges = 0
    elif count == 3 and dot(normal, normal) > 0:
        _unit(normal)
        if outside:
            for k in c.range_constexpr(3):
                normal[k] = -normal[k]
        z = dot(normal, axis)
        cross(axis, normal, v)
        cross(v, axis, u)
        length = _length(u)
        depth = dot(normal, a)
        tie = D(FRAME_EPS) if depth > radius * length + half * abs(z) else D(0)
        r = radius / length if length > tie else D(0)
        height = half if z > tie else (-half if z < -tie else D(0))
        for k in c.range_constexpr(3):
            x[k] = u[k] * r + height * axis[k]
        # If the plane cuts the cylinder, use a point in its section.
        # If the section meets only the boundary, an edge below finds it.
        scale = min(D(1), depth / max(dot(normal, x), D(1.0e-30)))
        for k in c.range_constexpr(3):
            x[k] *= scale
        # The projection onto the plane minimizes distance there. A line
        # from it to a triangle minimizer first enters through a violated
        # edge. Convexity makes that entry point a minimizer as well.
        distance = depth - dot(normal, x)
        for k in c.range_constexpr(3):
            y[k] = x[k] + distance * normal[k]
        edges = 0
        for j in c.range_constexpr(3):
            u.store(
                leading_slice(tri, (j + 1) % 3).load() - leading_slice(tri, j).load()
            )
            v.store(y.load() - leading_slice(tri, j).load())
            (side,) = local_arrays(1, (3,), D)
            cross(u, v, side)
            if dot(side, normal) * (-1 if outside else 1) < 0:
                edges |= 1 << j
        if edges == 0:
            best = _keep(x, y, left, right, best)
    while edges != 0:
        edge = 0 if (edges & 1) != 0 else (1 if (edges & 2) != 0 else 2)
        edges &= edges - 1
        _segment(
            leading_slice(tri, edge),
            leading_slice(tri, (edge + 1) % 3),
            axis,
            radius,
            half,
            x,
            y,
        )
        best = _keep(x, y, left, right, best)
    return best, outside


@common_kernel
@cute.jit
def _cylinders(
    delta: LocalTensor,
    a: CuteTensorLike,
    b: CuteTensorLike,
    ra: float | Float,
    ha: float | Float,
    rb: float | Float,
    hb: float | Float,
    left: LocalTensor,
    right: LocalTensor,
) -> None:
    """Side/side plus at most two cap solves, in A's centered frame."""
    n, e, p, q, x, y, offset = local_arrays(7, (3,), D)
    cross(a, b, n)
    sine2, cosine = dot(n, n), dot(a, b)
    za = dot(delta, a)
    # A relative frame error moves B by at most this much. Require
    # separation beyond it before centering, then project onto B itself.
    margin = FRAME_EPS * (rb + hb)
    side = ra + rb + margin
    if sine2 <= 1.0e-24 or (
        sine2 <= FRAME_EPS * FRAME_EPS and dot(delta, delta) - za * za > side * side
    ):
        for k in c.range_constexpr(3):
            e[k] = delta[k] - za * a[k]
        radial = cute.math.rsqrt(max((ra + rb) * (ra + rb), dot(e, e)))
        axial = za / max(ha + hb, abs(za))
        for k in c.range_constexpr(3):
            left[k] = a[k] * (ha * axial) + e[k] * (ra * radial)
            right[k] = delta[k] - a[k] * (hb * axial) - e[k] * (rb * radial)
        if sine2 > 1.0e-24:
            p.store(right.load() - delta.load())
            _point(p, b, rb, hb, q)
            right.store(delta.load() + q.load())
    else:
        sine = cute.math.sqrt(sine2)
        _unit(n)
        cross(n, a, e)
        tb = -dot(delta, e) / sine
        ta = za + tb * cosine
        interior = abs(ta) <= ha and abs(tb) <= hb
        if interior:
            separation = dot(delta, n)
            factor = separation / max(abs(separation), ra + rb)
            for k in c.range_constexpr(3):
                left[k] = ta * a[k] + ra * factor * n[k]
                right[k] = delta[k] + tb * b[k] - rb * factor * n[k]
        # Restrict the axial coordinates in order. Minimizing over all
        # other coordinates gives a convex function of the next height,
        # so an excluded minimizer clips to the nearer end of its interval.
        # First restrict A against infinite B, then B against finite A.
        # In each cap choose x along the other axis projected onto the
        # disk, and y along the common perpendicular. At fixed x the
        # minimizing y is the opposing center clamped to the disk chord.
        first = abs(ta) > ha
        pending = not interior
        while pending:
            r, h = (ra if first else rb), (ha if first else hb)
            radius, half = (rb if first else ra), (hb if first else ha)
            height = ta if first else tb
            for k in c.range_constexpr(3):
                p[k] = a[k] if first else b[k]
                q[k] = b[k] if first else a[k]
                offset[k] = (h if height > 0 else -h) * p[k] + (
                    -delta[k] if first else delta[k]
                )
            cross(n, p, e)
            if not first:
                for k in c.range_constexpr(3):
                    e[k] = -e[k]
            z0, y0 = dot(offset, q), dot(offset, n)
            x0 = cosine * dot(offset, e) - sine * dot(offset, p)
            # Convex value function in x. Bisect its derivative in a
            # rational half-angle coordinate to resolve both rim endpoints.
            lo, hi = D(-1), D(1)
            xx, yy, den = D(0), D(0), D(1)
            for _ in c.range(32, unroll=4):
                t = (lo + hi) * 0.5
                # Scale all lengths by the same positive denominator.
                den = 1 + t * t
                xx = r * (2 * t)
                chord = r * (1 - t * t)
                yy = min(chord, max(-chord, -y0 * den))
                u, v, z = (
                    x0 * den + cosine * xx,
                    y0 * den + yy,
                    (D(0) if first else z0 * den + sine * xx),
                )
                axial = sine * (z - min(half * den, max(-half * den, z))) * chord
                slope = _slope(
                    axial, cosine * u * chord + abs(v) * xx, u * u + v * v, radius * den
                )
                lo = t if slope < 0 else lo
                hi = t if slope > 0 else hi
            xx, yy = xx / den, yy / den
            for k in c.range_constexpr(3):
                x[k] = offset[k] + xx * e[k] + yy * n[k]
            tb = dot(x, q)
            pending = first and abs(tb) > half
            if not pending:
                _point(x, q, radius, half, y)
                if first:
                    left.store(x.load() + delta.load())
                    right.store(y.load() + delta.load())
                else:
                    left.store(y.load())
                    right.store(x.load())
            first = c.Boolean(False)


@common_kernel
@cute.jit
def pair_distance(
    state: ShapeStateData,
    result: CuteTensorLike,
    status: CuteTensorLike,
    w: int | Integer,
    row: int | Integer,
    a_id: int | Integer,
    b_id: int | Integer,
    normals: CuteTensorLike | None,
    feature: CuteTensorLike | None,
    canonical: CanonicalFeature | None,
) -> None:

    swap = state.shapes.load(a_id, 0) != 3
    shape, other = (b_id if swap else a_id), (a_id if swap else b_id)
    origin, center, direction, target, tangent, witness = local_arrays(6)
    axis, delta, second, left, right, p, q = local_arrays(7, (3,), D)
    left.fill(0.0)
    right.fill(0.0)
    for k in c.range_constexpr(3):
        origin[k] = state.pose.load((w, state.shapes.load(shape, 1), k))
    shape_axis(state, w, shape, origin, center, direction)
    for k in c.range_constexpr(3):
        axis[k] = D(direction[k])
    _unit(axis)
    radius, half = D(state.data.load(shape, 12)), D(state.data.load(shape, 13))
    kind = c.Int32(-1)
    if other >= 0:
        kind = state.shapes.load(other, 0)
    overlap = c.Boolean(False)
    (mesh,) = local_arrays(1, (3, 3))
    count = c.Int32(3)
    if other < 0:
        count = mesh_simplex(state, w, other, feature, origin, mesh)
    if count == 1:
        for k in c.range_constexpr(3):
            right[k] = D(mesh[0, k]) - D(center[k])
        _point(right, axis, radius, half, left)
    elif kind == 0 or kind == 2 or kind == 3:
        shape_axis(state, w, other, origin, target, tangent)
        for k in c.range_constexpr(3):
            delta[k] = D(target[k]) - D(center[k])
            second[k] = D(tangent[k])
        if kind != 0:
            _unit(second)
        r, h = D(state.data.load(other, 12)), D(state.data.load(other, 13))
        if kind == 3:
            _cylinders(delta, axis, second, radius, half, r, h, left, right)
        else:
            if kind == 0:
                right.store(delta.load())
                _point(right, axis, radius, half, left)
            else:
                for k in c.range_constexpr(3):
                    p[k], q[k] = delta[k] - h * second[k], delta[k] + h * second[k]
                _segment(p, q, axis, radius, half, left, right, r)
            delta.store(left.load() - right.load())
            square = dot(delta, delta)
            overlap = square <= r * r
            fraction = min(D(1), r * cute.math.rsqrt(max(square, D(1.0e-60))))
            for k in c.range_constexpr(3):
                right[k] += delta[k] * fraction
    else:
        (tri,) = local_arrays(1, (3, 3), D)
        best = D(1.0e100)
        outside = other < 0
        for f in c.range(face_count(state, other)):
            start, fans = face_fan(state, other, f)
            for fi in c.range(fans):
                if other >= 0:
                    polygon_triangle(state, w, other, start, fi, origin, mesh)
                for j in c.range_constexpr(3):
                    for k in c.range_constexpr(3):
                        tri[j, k] = D(mesh[j, k]) - D(center[k])
                best, exterior = _triangle(
                    tri, count, other >= 0, axis, radius, half, left, right, best
                )
                outside = outside or exterior
        overlap = not outside
    delta.store(left.load() - right.load())
    gap = _length(delta)
    inv_gap = cute.math.rsqrt(max(dot(delta, delta), D(1.0e-60)))
    separate = not overlap and gap > D(1.0e-12) * max(radius, half)
    status[w, row, 0], status[w, row, 1] = (1 if separate else 2), 1
    result[w, row, 0] = c.Float32(gap) if separate else 0.0
    for k in c.range_constexpr(3):
        witness[k] = center[k] + c.Float32(right[k])
        result[w, row, 1 + k] = (
            origin[k] + center[k] + c.Float32(right[k] if swap else left[k])
        )
        result[w, row, 4 + k] = (
            origin[k] + center[k] + c.Float32(left[k] if swap else right[k])
        )
        if c.const_expr(normals is not None):
            assert normals is not None
            normals[w, row, k] = (
                c.Float32((-delta[k] if swap else delta[k]) * inv_gap)
                if separate
                else 0.0
            )
    if c.const_expr(canonical is not None):
        assert canonical is not None
        ids, weights = canonical[3], canonical[4]
        weights[0], weights[1], weights[2], weights[3] = 1.0, -1.0, 0.0, 0.0
        if b_id < 0:
            assert state.positions is not None
            mesh_weights(state.positions, w, ids, weights, witness, origin)
            canonical_mesh_feature(canonical)
            canonical_edge_weights(state.positions, w, ids, weights, origin, witness)
