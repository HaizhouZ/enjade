# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""Shared mesh and primitive contact geometry and conservative bounds."""

from cutlass.cute import Boolean, Float, Integer
from kCuteDSL.core import GMemRead, common_kernel
from kCuteDSL.dsl import cute, cutlass
from kCuteDSL.types import F32, I32, CuteTensorLike

from enjade.backend.device.spec import Addressable
from enjade.backend.math.common import cross, dot, nextafter
from enjade.backend.views.common import leading_slice, local_arrays
from enjade.core.fields.spec import Field
from enjade.core.fields.spec import ShapeField as S
from enjade.core.geometry.affine_geometry.common import pair_distance as affine_distance
from enjade.core.geometry.cylinder.common import pair_distance as cylinder_distance
from enjade.core.geometry.features.components import (
    MotionBoundsData,
    ShapeStateData,
)
from enjade.core.geometry.simplex.common import (
    CanonicalFeature,
    box_mesh_distance,
    canonical_edge_weights,
    canonical_mesh_feature,
    closest_triangle,
    face_count,
    face_fan,
    mesh_simplex,
    mesh_weights,
    norm,
    polygon_triangle,
    rigid_support,
    segment_triangle,
    segment_witness,
    shape_axis,
    shape_segment,
    triangle_projection,
    triangle_simplex,
)
from enjade.core.layout.body_math.common import pose_matrix


@common_kernel
@cute.jit
def _plane_gap(
    state: ShapeStateData,
    w: int | Integer,
    poly: int | Integer,
    other: int | Integer,
    direction: CuteTensorLike,
    origin: CuteTensorLike,
    tri: CuteTensorLike,
    sa: CuteTensorLike,
    sb: CuteTensorLike,
) -> float | Float:
    (reverse,) = local_arrays(1)
    for k in cutlass.range_constexpr(3):
        reverse[k] = -direction[k]
    rigid_support(state, w, poly, reverse, origin, sa)
    lower = dot(sa, direction)
    if other >= 0:
        rigid_support(state, w, other, direction, origin, sb)
        lower -= dot(sb, direction)
    else:
        lower -= max(
            dot(direction, leading_slice(tri, 0)),
            max(
                dot(direction, leading_slice(tri, 1)),
                dot(direction, leading_slice(tri, 2)),
            ),
        )
    return lower


@common_kernel
@cute.jit
def _polygon_distance(
    state: ShapeStateData,
    Result: CuteTensorLike,
    Status: CuteTensorLike,
    w: int | Integer,
    row: int | Integer,
    a_id: int | Integer,
    b_id: int | Integer,
    Normals: CuteTensorLike | None,
    feature: CuteTensorLike | None,
    canonical: CanonicalFeature | None,
) -> None:
    """Finite face/edge enumeration using the same polygon table as plane contacts."""

    swap = state.shapes.load(a_id, 0) != 1 and state.shapes.load(a_id, 0) != 4
    poly = b_id if swap else a_id
    other = a_id if swap else b_id
    curved = cutlass.Boolean(False)
    if other >= 0:
        curved = state.shapes.load(other, 0) != 1 and state.shapes.load(other, 0) != 4
    base = other if curved else poly
    origin, left, right, x, y, axis, sa, sb, p, q = local_arrays(10)
    face, tri = local_arrays(2, (3, 3))
    for k in cutlass.range_constexpr(3):
        origin[k] = state.pose.load((w, state.shapes.load(base, 1), k))
    count = cutlass.Int32(3)
    if other < 0:
        count = mesh_simplex(state, w, other, feature, origin, tri)
    best = cutlass.Float32(3.402823466e38)
    left.fill(0.0)
    right.fill(0.0)
    unresolved = cutlass.Boolean(False)
    second = -1 if curved else other
    # At small gaps the difference of two FP32 witnesses can be a poor
    # normal. Compare its support bound with both solids' face normals.
    # Always project the full solids, including for containment.
    direction, u, v = local_arrays(3)
    gap = cutlass.Float32(0)
    axis.fill(0.0)
    exterior = cutlass.Boolean(False)
    if curved:
        shape_axis(state, w, other, origin, p, q)
    first_count = face_count(state, poly)
    total = first_count
    if second >= 0:
        total += face_count(state, second)
    for f in cutlass.range(total):
        shape = poly if f < first_count else second
        index = f if f < first_count else f - first_count
        start, fans = face_fan(state, shape, index)
        polygon_triangle(state, w, shape, start, 0, origin, face)
        for k in cutlass.range_constexpr(3):
            u[k] = face[1, k] - face[0, k]
            v[k] = face[2, k] - face[0, k]
        cross(u, v, direction)
        size = norm(direction)
        if size > 0:
            sign = -1.0 if f < first_count else 1.0
            for k in cutlass.range_constexpr(3):
                direction[k] *= sign / size
            if curved:
                exterior = exterior or dot(direction, p) < dot(
                    direction, leading_slice(face, 0)
                )
            lower = _plane_gap(state, w, poly, other, direction, origin, tri, sa, sb)
            if lower > gap:
                gap = lower
                axis.store(direction.load())
                # A support vertex projecting onto this face attains the
                # lower bound. No edge pair can improve that distance.
                generator = cutlass.Boolean(False)
                if curved and state.pose_extent == 12:
                    generator = state.shapes.load(other, 0) == 3
                if second >= 0 or generator:
                    # Try the generator midpoint. The distance bound still
                    # uses the complete cylinder, including both cap rims.
                    if generator:
                        rigid_support(
                            state, w, other, direction, origin, sb, centered=True
                        )
                    for fi in cutlass.range(fans):
                        polygon_triangle(state, w, shape, start, fi, origin, face)
                        for k in cutlass.range_constexpr(3):
                            x[k] = sb[k] if f < first_count else sa[k]
                        closest_triangle(
                            leading_slice(face, 0),
                            leading_slice(face, 1),
                            leading_slice(face, 2),
                            x,
                            y,
                        )
                        u.store(x.load() - y.load())
                        distance = norm(u)
                        if distance < best:
                            best = distance
                            for k in cutlass.range_constexpr(3):
                                left[k] = y[k] if f < first_count else x[k]
                                right[k] = x[k] if f < first_count else y[k]
    if curved:
        shape_segment(state, w, other, origin, sa, sb, p, q)
    candidate = cutlass.Float32(0)
    certified = gap > 0 and best <= gap + 4 * 2**-23 * max(norm(left), norm(right))
    for f in cutlass.range(0 if certified else first_count):
        start, fans = face_fan(state, poly, f)
        for fi in cutlass.range(0 if certified else fans):
            polygon_triangle(state, w, poly, start, fi, origin, face)
            if curved:
                if state.pose_extent == 12:
                    Status[w, row, 0] = 3
                    affine_distance(
                        state,
                        Result,
                        Status,
                        w,
                        row,
                        other,
                        cutlass.Int32(-1),
                        Normals,
                        face=face,
                    )
                    candidate = Result[w, row, 0]
                    if Status[w, row, 0] == 3:
                        unresolved = True
                        candidate = cutlass.Float32(3.402823466e38)
                    for k in cutlass.range_constexpr(3):
                        x[k] = Result[w, row, 4 + k] - origin[k]
                        y[k] = Result[w, row, 1 + k] - origin[k]
                else:
                    segment_triangle(
                        p,
                        q,
                        leading_slice(face, 0),
                        leading_slice(face, 1),
                        leading_slice(face, 2),
                        y,
                        x,
                    )
                    direction.store(x.load() - y.load())
                    length = norm(direction)
                    radius = state.data.load(other, 12)
                    candidate = max(0.0, length - radius)
                    for k in cutlass.range_constexpr(3):
                        y[k] += radius * direction[k] / max(length, 1.0e-30)
                # Adjacent faces can attain the same separation along a
                # cylinder generator. Prefer the smaller moment arm only
                # when both distances match the whole-solid certificate.
                take = candidate < best
                if (
                    state.shapes.load(other, 0) == 3
                    and gap > 0
                    and min(candidate, best) > 0
                ):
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
                    if (
                        state.pose_extent == 12
                        and candidate > 0
                        and best > gap
                        and candidate <= best + 64 * 2**-23 * scale
                        and Status[w, row, 0] == 1
                    ):
                        for k in cutlass.range_constexpr(3):
                            assert Normals is not None
                            direction[k] = -Normals[w, row, k]
                        lower = _plane_gap(
                            state, w, poly, other, direction, origin, tri, u, v
                        )
                        if lower > gap:
                            gap = lower
                            axis.store(direction.load())
                    # A matching support bound proves optimal distance.
                    # On a generator, also require the shortest possible
                    # moment arm: no component tangent to the support plane.
                    if (
                        state.pose_extent == 12
                        and gap > 0
                        and best <= gap + 4 * 2**-23 * scale
                    ):
                        certified = cutlass.Boolean(True)
                        if state.shapes.load(other, 0) == 3:
                            u.store(right.load() - sa.load())
                            cross(u, axis, v)
                            certified = norm(v) <= 8 * 2**-23 * norm(u)
            else:
                for g in cutlass.range(face_count(state, second)):
                    offset, pieces = face_fan(state, second, g)
                    for gi in cutlass.range(pieces):
                        if second >= 0:
                            polygon_triangle(state, w, second, offset, gi, origin, tri)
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
        (certificate,) = local_arrays(1)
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
        Result[w, row, 0] = 0.0
        Status[w, row, 0], Status[w, row, 1] = 3, 0
    else:
        Result[w, row, 0] = size if separated else 0.0
        Status[w, row, 0], Status[w, row, 1] = (1 if separated else 2), 1
    for k in cutlass.range_constexpr(3):
        Result[w, row, 1 + k] = origin[k] + (right[k] if swap else left[k])
        Result[w, row, 4 + k] = origin[k] + (left[k] if swap else right[k])
        if cutlass.const_expr(Normals is not None):
            assert Normals is not None
            Normals[w, row, k] = -axis[k] if swap else axis[k]
    if cutlass.const_expr(canonical is not None):
        assert canonical is not None
        ids, weights = canonical[3], canonical[4]
        weights[0], weights[1], weights[2], weights[3] = 1.0, -1.0, 0.0, 0.0
        if b_id < 0:
            assert state.positions is not None
            mesh_weights(state.positions, w, ids, weights, right, origin)
            canonical_mesh_feature(canonical)
            canonical_edge_weights(state.positions, w, ids, weights, origin, right)


@common_kernel
@cute.jit
def pair_distance(
    state: ShapeStateData,
    Result: CuteTensorLike,
    Status: CuteTensorLike,
    w: int | Integer,
    row: int | Integer,
    a_id: int | Integer,
    b_id: int | Integer,
    Normals: CuteTensorLike | None = None,
    feature: CuteTensorLike | None = None,
    canonical: CanonicalFeature | None = None,
    mesh_support: bool = True,
) -> None:
    Status[w, row, 0], Status[w, row, 1] = 3, 0
    for k in cutlass.range_constexpr(7):
        Result[w, row, k] = 0.0
    if cutlass.const_expr(Normals is not None):
        assert Normals is not None
        for k in cutlass.range_constexpr(3):
            Normals[w, row, k] = 0.0
    kind = state.shapes.load(a_id, 0)
    other = cutlass.Int32(-1)
    if b_id >= 0:
        other = state.shapes.load(b_id, 0)
    if state.pose_extent != 12 and (kind == 3 or other == 3):
        if cutlass.const_expr(state.packed is not None):
            cylinder_distance(
                state, Result, Status, w, row, a_id, b_id, Normals, feature, canonical
            )
    elif kind == 1 and b_id < 0:
        box_mesh_distance(
            state,
            Result,
            Status,
            w,
            row,
            a_id,
            b_id,
            Normals,
            feature,
            canonical,
            mesh_support,
        )
    elif kind == 1 or kind == 4 or other == 1 or other == 4:
        if cutlass.const_expr(state.packed is not None):
            _polygon_distance(
                state, Result, Status, w, row, a_id, b_id, Normals, feature, canonical
            )
    elif state.pose_extent == 12:
        affine_distance(
            state,
            Result,
            Status,
            w,
            row,
            a_id,
            b_id,
            Normals,
            feature,
            canonical,
            mesh_support,
        )
    else:
        Shapes, Data = state.shapes, state.data
        Q, Pose = state.positions, state.pose
        valid = cutlass.Boolean(False)
        if a_id >= 0:
            shapes_active = Shapes.load(a_id, 0) == 0 or Shapes.load(a_id, 0) == 2
            if shapes_active:
                if b_id < 0:
                    valid = True
                else:
                    valid = Shapes.load(b_id, 0) == 0 or Shapes.load(b_id, 0) == 2
        if valid:
            origin, p0, p1, center, axis, left, right = local_arrays(
                7, (3,), cutlass.Float32
            )
            for k in cutlass.range_constexpr(3):
                origin[k] = Pose.load((w, Shapes.load(a_id, 1), k))
            shape_segment(state, w, a_id, origin, center, axis, p0, p1)
            rb = cutlass.Float32(0)
            if b_id < 0:
                mesh = cute.make_rmem_tensor(cute.make_layout((3, 3)), cutlass.Float32)
                count = mesh_simplex(state, w, b_id, feature, origin, mesh)
                a, b, c = (
                    leading_slice(mesh, 0),
                    leading_slice(mesh, 1),
                    leading_slice(mesh, 2),
                )
                if count == 1:
                    for k in cutlass.range_constexpr(3):
                        right[k] = a[k]
                    segment_witness(p0, p1, right, right, left, right)
                elif count == 2:
                    segment_witness(p0, p1, a, b, left, right)
                elif Shapes.load(a_id, 0) == 0:
                    closest_triangle(a, b, c, center, right)
                    for k in cutlass.range_constexpr(3):
                        left[k] = center[k]
                else:
                    segment_triangle(p0, p1, a, b, c, left, right)
            else:
                q0, q1 = local_arrays(2)
                shape_segment(state, w, b_id, origin, center, axis, q0, q1)
                segment_witness(p0, p1, q0, q1, left, right, centered=True)
                rb = Data.load(b_id, 12)
            if cutlass.const_expr(canonical is not None):
                assert canonical is not None
                contact_ids, contact_weights = canonical[3], canonical[4]
                for h in cutlass.range_constexpr(4):
                    contact_weights[h] = 0.0
                contact_weights[0], contact_weights[1] = 1.0, -1.0
                if b_id < 0:
                    assert Q is not None
                    mesh_weights(Q, w, contact_ids, contact_weights, right, origin)
                    canonical_mesh_feature(canonical)
                    if contact_ids[3] < 0:
                        q0, q1 = local_arrays(2)
                        for k in cutlass.range_constexpr(3):
                            q0[k] = Q.load((w, contact_ids[1], k)) - origin[k]
                            other = (
                                contact_ids[2]
                                if contact_ids[2] >= 0
                                else contact_ids[1]
                            )
                            q1[k] = Q.load((w, other, k)) - origin[k]
                        segment_witness(p0, p1, q0, q1, left, right)
            square = cutlass.Float32(0)
            for k in cutlass.range_constexpr(3):
                square += (left[k] - right[k]) * (left[k] - right[k])
            length = cute.math.sqrt(square)
            gap = length - Data.load(a_id, 12) - rb
            for k in cutlass.range_constexpr(3):
                direction = (left[k] - right[k]) / max(length, 1e-30)
                if cutlass.const_expr(Normals is not None):
                    assert Normals is not None
                    Normals[w, row, k] = direction if gap >= 0 else 0.0
                left[k] -= Data.load(a_id, 12) * direction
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
                b_id_active = b_id < 0
                if b_id_active:
                    assert Q is not None
                    canonical_edge_weights(
                        Q, w, canonical[3], canonical[4], origin, right
                    )


@common_kernel
@cute.jit
def shape_direction(
    state: ShapeStateData,
    w: int | Integer,
    shape: int | Integer,
    normal: CuteTensorLike,
) -> float | Float:
    bound = cutlass.Float32(0)
    assert state.motion is not None and state.radii is not None
    delta = state.with_pose(state.motion)
    if state.pose_extent == 12:
        # An affine increment is itself a point map; its support gives the
        # minimum normal displacement over the entire shape, not one witness.
        zero, query, point = local_arrays(3)
        for k in cutlass.range_constexpr(3):
            zero[k], query[k] = 0.0, -normal[k]
        rigid_support(delta, w, shape, query, zero, point)
        value = cutlass.Float32(0)
        magnitude = cutlass.Float32(0)
        body = state.shapes.load(shape, 1)
        for k in cutlass.range_constexpr(3):
            value = cute.math.fma(
                normal[k], point[k], value, rounding=cute.math.RoundingMode.DOWN
            )
            magnitude += abs(normal[k] * state.motion.load((w, body, k)))
            for j in cutlass.range_constexpr(3):
                magnitude += abs(
                    normal[k] * state.motion.load((w, body, 3 + 3 * j + k))
                ) * state.radii.load(shape)
        bound = cute.math.add(
            value, -64 * 2**-23 * magnitude, rounding=cute.math.RoundingMode.DOWN
        )
    else:
        Shapes, Radii = state.shapes, state.radii
        Pose = state.pose
        body = Shapes.load(shape, 1)
        origin, theta, angular_direction, query, point = local_arrays(
            5, (3,), cutlass.Float32
        )
        for i in cutlass.range_constexpr(3):
            origin[i] = Pose.load((w, body, i))
            theta[i] = state.motion.load((w, body, 3 + i))
        cross(normal, theta, angular_direction)
        for i in cutlass.range_constexpr(3):
            query[i] = -angular_direction[i]
        rigid_support(state, w, shape, query, origin, point)
        value = cutlass.Float32(0)
        theta2 = cutlass.Float32(0)
        normal2 = cutlass.Float32(0)
        for i in cutlass.range_constexpr(3):
            value = cute.math.fma(
                normal[i],
                state.motion.load((w, body, i)),
                value,
                rounding=cute.math.RoundingMode.DOWN,
            )
            value = cute.math.fma(
                angular_direction[i],
                point[i],
                value,
                rounding=cute.math.RoundingMode.DOWN,
            )
            theta2 = cute.math.fma(
                theta[i], theta[i], theta2, rounding=cute.math.RoundingMode.UP
            )
            normal2 = cute.math.fma(
                normal[i], normal[i], normal2, rounding=cute.math.RoundingMode.UP
            )
        infinity = cutlass.Float32(float("inf"))
        normal_length = nextafter(cute.math.sqrt(normal2), infinity)
        radius = Radii.load(shape)
        curvature = cute.math.mul(
            0.5, normal_length, rounding=cute.math.RoundingMode.UP
        )
        curvature = cute.math.mul(curvature, theta2, rounding=cute.math.RoundingMode.UP)
        curvature = cute.math.mul(curvature, radius, rounding=cute.math.RoundingMode.UP)
        value = cute.math.add(value, -curvature, rounding=cute.math.RoundingMode.DOWN)
        # Support/rotation inputs are FP32. Reserve rounding margin independently of
        # the physical gap; the principal-motion curvature remains the same bound.
        norm_product = cute.math.mul(
            normal2, theta2, rounding=cute.math.RoundingMode.UP
        )
        margin = cute.math.mul(
            64 * 2**-23,
            nextafter(cute.math.sqrt(norm_product), infinity),
            rounding=cute.math.RoundingMode.UP,
        )
        margin = cute.math.mul(margin, radius, rounding=cute.math.RoundingMode.UP)
        bound = cute.math.add(value, -margin, rounding=cute.math.RoundingMode.DOWN)
    return bound


@common_kernel
@cute.jit
def vertex_shape(I: GMemRead[I32], vertex: int | Integer) -> int | Integer:
    shape = cutlass.Int32(-1)
    if I.load(Field.vertex_shape) != 0:
        shape = I.load(I.load(Field.vertex_shape) + 2 * vertex) - 1
    return shape


@common_kernel
@cute.jit
def vertex_extent(I: GMemRead[I32], vertex: int | Integer) -> float | Float:
    radius = cutlass.Float32(0)
    if I.load(Field.vertex_shape) != 0:
        radius = I.load(I.load(Field.vertex_shape) + 2 * vertex + 1).bitcast(
            cutlass.Float32
        )
    return radius


@common_kernel
@cute.jit
def shape_pair_eligible(
    kind: int | Integer, left: int | Integer, right: int | Integer, I: CuteTensorLike
) -> bool | Boolean:
    valid = cutlass.Boolean(True)
    if kind == 0 and I[Field.vertex_shape] != 0:
        a = vertex_shape(GMemRead(I, alignment_bytes=4), left)
        b = vertex_shape(
            GMemRead(I, alignment_bytes=4), I[I[Field.surface_tri_indices] + 3 * right]
        )
        if b >= 0:
            # Shape/triangle is owned by the shape query. Vertex/shape is
            # retained only for isolated points without an incident triangle.
            valid = (a >= 0 and a < b) or a == -1
    return valid


@common_kernel
@cute.jit
def swept_shape_bounds(
    I: Addressable,
    F: Addressable,
    Pose: CuteTensorLike,
    Motion: CuteTensorLike,
    world: int | Integer,
    shape: int | Integer,
    bounds: CuteTensorLike,
) -> None:
    # Support extrema plus whole-shape directional motion cover every fraction
    # of the existing rigid proposal, including rotation about a fixed origin.
    shape_state = ShapeStateData.from_packed(
        GMemRead(I, alignment_bytes=4),
        GMemRead(F, alignment_bytes=4),
        GMemRead(Pose, alignment_bytes=4),
        cute.size(Pose, mode=[2]),
        motion=GMemRead(Motion, alignment_bytes=4),
    )
    Shapes, Radii = shape_state.shapes, shape_state.radii
    assert Radii is not None
    origin, normal, query, point = local_arrays(4, (3,), cutlass.Float32)
    body = Shapes.load(shape, 1)
    for k in cutlass.range_constexpr(3):
        origin[k] = Pose[world, body, k]
    for axis in cutlass.range_constexpr(3):
        for side in cutlass.range_constexpr(2):
            for k in cutlass.range_constexpr(3):
                normal[k] = cutlass.Float32(k == axis) * (1 - 2 * side)
                query[k] = -normal[k]
            rigid_support(shape_state, world, shape, query, origin, point)
            motion = shape_direction(shape_state, world, shape, normal)
            pad = 64 * 2**-23 * max(1.0, abs(origin[axis]) + Radii.load(shape))
            sign = cutlass.Float32(1 - 2 * side)
            value = cute.math.add(
                sign * origin[axis],
                sign * point[axis],
                rounding=cute.math.RoundingMode.DOWN,
            )
            value = cute.math.add(
                value,
                min(cutlass.Float32(0), motion),
                rounding=cute.math.RoundingMode.DOWN,
            )
            value = cute.math.add(value, -pad, rounding=cute.math.RoundingMode.DOWN)
            bounds[side, axis] = sign * value


@common_kernel
@cute.jit
def search_bound(
    motion: MotionBoundsData,
    vertex: int | Integer,
    axis: int | Integer,
    side: int | Integer,
    start: float | Float,
    end: float | Float,
) -> float | Float:
    I, Delta, world = motion.integers, motion.displacement, motion.world
    curved, analytic = motion.curved, motion.analytic
    value = cutlass.Float32(0)
    if side == 0:
        value = min(start, end) - (Delta[world, vertex, 3] if curved else 0.0)
    else:
        value = max(start, end) + (Delta[world, vertex, 3] if curved else 0.0)
    if analytic and vertex_shape(GMemRead(I, alignment_bytes=4), vertex) >= 0:
        value = Delta[world, vertex, 4 + 3 * side + axis]
    return value


@common_kernel
@cute.jit
def transform_point(
    Pose: GMemRead[F32],
    world: int | Integer,
    body: int | Integer,
    local: CuteTensorLike,
    out: CuteTensorLike,
    pose_extent: int | Integer,
    affine: bool = False,
) -> None:
    (R,) = local_arrays(1, (3, 3))
    pose_matrix(Pose, world, body, R, pose_extent, affine)
    for k in cutlass.range_constexpr(3):
        out[k] = Pose.load((world, body, k))
        for j in cutlass.range_constexpr(3):
            out[k] += R[k, j] * local[j]


@common_kernel
@cute.jit
def plane_sample(
    I: GMemRead[I32],
    F: GMemRead[F32],
    Pose: GMemRead[F32],
    world: int | Integer,
    vertex: int | Integer,
    normal: CuteTensorLike,
    point: CuteTensorLike,
    available: CuteTensorLike,
    pose_extent: int | Integer,
) -> None:
    """COM-local surface sample; zero availability means no shape sample."""
    meta = I.load((world, Field.shape_geometry))
    mapping = I.load((world, meta + S.plane_map)) + 2 * vertex
    shape, sample = (I.load((world, mapping)), I.load((world, mapping + 1)))
    available[0] = 0
    if shape >= 0:
        data = I.load((world, meta + S.data)) + 15 * shape
        body = I.load((world, I.load((world, meta + S.shapes)) + 4 * shape + 1))
        kind = I.load((world, I.load((world, meta + S.shapes)) + 4 * shape))
        R = cute.make_rmem_tensor(cute.make_layout((3, 3)), cutlass.Float32)
        d, local_d, p = local_arrays(3, (3,), cutlass.Float32)
        pose_matrix(Pose, world, body, R, pose_extent)
        for k in cutlass.range_constexpr(3):
            d[k] = 0.0
            for j in cutlass.range_constexpr(3):
                d[k] -= R[j, k] * normal[j]
        if kind == 1 or kind == 4:
            start = I.load((world, I.load((world, meta + S.ranges)) + 2 * shape))
            face_count = I.load(
                (world, I.load((world, meta + S.ranges)) + 2 * shape + 1)
            )
            face = cutlass.Int32(start)
            best = cutlass.Float32(-cutlass.Float32(float("inf")))
            for f in cutlass.range(face_count):
                score = cutlass.Float32(0)
                for k in cutlass.range_constexpr(3):
                    score += (
                        F.load(
                            (
                                world,
                                I.load((world, meta + S.normals)) + 3 * (start + f) + k,
                            )
                        )
                        * d[k]
                    )
                if score > best:
                    best, face = (score, start + f)
            first = I.load((world, I.load((world, meta + S.faces)) + 2 * face))
            count = I.load((world, I.load((world, meta + S.faces)) + 2 * face + 1))
            if sample < min(count, 4):
                corner = first + sample * count // min(count, 4)
                v = I.load((world, I.load((world, meta + S.corners)) + corner))
                available[0] = 1
                for k in cutlass.range_constexpr(3):
                    point[k] = F.load(
                        (world, I.load((world, meta + S.polygon_points)) + 3 * v + k)
                    )
        else:
            for k in cutlass.range_constexpr(3):
                local_d[k] = 0.0
                for j in cutlass.range_constexpr(3):
                    local_d[k] += F.load((world, data + 3 + 3 * j + k)) * d[j]
            radial = cute.math.sqrt(local_d[0] * local_d[0] + local_d[1] * local_d[1])
            length = cute.math.sqrt(radial * radial + local_d[2] * local_d[2])
            for k in cutlass.range_constexpr(3):
                p[k] = F.load((world, data + 12)) * local_d[k] / max(length, 1e-30)
            available[0] = 1 if sample == 0 else 0
            if kind == 2:
                p[2] += (
                    F.load((world, data + 13))
                    if local_d[2] >= 0
                    else -F.load((world, data + 13))
                )
                if local_d[2] == 0:
                    p[2] = (
                        F.load((world, data + 13))
                        if sample == 0
                        else -F.load((world, data + 13))
                    )
                    available[0] = 1
            elif kind == 3:
                for k in cutlass.range_constexpr(2):
                    p[k] = F.load((world, data + 12)) * local_d[k] / max(radial, 1e-30)
                p[2] = (
                    F.load((world, data + 13))
                    if local_d[2] >= 0
                    else -F.load((world, data + 13))
                )
                if radial == 0:
                    p[0] = (
                        F.load((world, data + 12))
                        if sample == 0
                        else -F.load((world, data + 12))
                        if sample == 2
                        else 0.0
                    )
                    p[1] = (
                        F.load((world, data + 12))
                        if sample == 1
                        else -F.load((world, data + 12))
                        if sample == 3
                        else 0.0
                    )
                    available[0] = 1
                elif local_d[2] == 0 and sample < 2:
                    p[2] = (
                        F.load((world, data + 13))
                        if sample == 0
                        else -F.load((world, data + 13))
                    )
                    available[0] = 1
            for k in cutlass.range_constexpr(3):
                point[k] = F.load((world, data + k))
                for j in cutlass.range_constexpr(3):
                    point[k] += F.load((world, data + 3 + 3 * k + j)) * p[j]


@common_kernel
@cute.jit
def plane_positions(
    I: GMemRead[I32],
    F: GMemRead[F32],
    Q: GMemRead[F32],
    Pose: GMemRead[F32],
    Prior: GMemRead[F32],
    State: GMemRead[F32],
    w: int | Integer,
    plane: int | Integer,
    vertex: int | Integer,
    point: CuteTensorLike,
    previous: CuteTensorLike,
    pose_extent: int | Integer,
    prior_extent: int | Integer,
    affine: bool = False,
) -> None:
    for k in cutlass.range_constexpr(3):
        point[k] = Q.load((vertex, k))
        previous[k] = F.load(I.load(Field.old_q) + 3 * vertex + k)
    if State.load((plane, vertex, 7, w)) > 0:
        (local,) = local_arrays(1, (3,), cutlass.Float32)
        body = I.load(I.load(Field.vertex_body) + vertex)
        for k in cutlass.range_constexpr(3):
            local[k] = State.load((plane, vertex, 4 + k, w))
        transform_point(Pose, w, body, local, point, pose_extent, affine)
        transform_point(Prior, w, body, local, previous, prior_extent, affine)


@common_kernel
@cute.jit
def local_pair_radius(
    kind: int | Integer,
    left: int | Integer,
    right: int | Integer,
    I: GMemRead[I32],
    Motion: GMemRead[F32],
    world: int | Integer,
    margin: float | Float,
    analytic: bool = False,
) -> float | Float:
    a = cutlass.Float32(0.0)
    b = cutlass.Float32(0.0)
    if kind == 0:
        a = Motion.load((world, left)) + (vertex_extent(I, left) if analytic else 0.0)
        for h in cutlass.range_constexpr(3):
            v = I.load(I.load(Field.surface_tri_indices) + 3 * right + h)
            b = max(
                b, Motion.load((world, v)) + (vertex_extent(I, v) if analytic else 0.0)
            )
    else:
        for h in cutlass.range_constexpr(2):
            va = I.load(I.load(Field.surface_edge_indices) + 4 * left + 2 + h)
            vb = I.load(I.load(Field.surface_edge_indices) + 4 * right + 2 + h)
            a = max(a, Motion.load((world, va)))
            b = max(b, Motion.load((world, vb)))
    return margin + a + b


@common_kernel
@cute.jit
def primitive_pair(
    I: GMemRead[I32],
    left: int | Integer,
    right: int | Integer,
    pair: CuteTensorLike,
    canonical: bool = False,
) -> None:
    """Decode the native VT query identity into its actual geometry pair."""
    a = vertex_shape(I, left)
    v = I.load(I.load(Field.surface_tri_indices) + 3 * right)
    b = vertex_shape(I, v)
    pair[0] = a
    pair[1] = b if b >= 0 else -1 - right
    if a < 0:
        pair[0] = b
        pair[1] = -1 - I.load(I.load(Field.shape_geometry) + S.triangles) - left
    if canonical and pair[1] >= 0 and (pair[0] > pair[1]):
        saved = cutlass.Int32(pair[0])
        pair[0], pair[1] = (pair[1], saved)


@common_kernel
@cute.jit
def primitive_ids(
    I: GMemRead[I32], a: int | Integer, b: int | Integer, ids: CuteTensorLike
) -> None:
    meta = I.load(Field.shape_geometry)
    proxies = I.load(meta + S.proxies)
    triangles = I.load(meta + S.triangles)
    ids[0] = I.load(proxies + a)
    for h in cutlass.range_constexpr(1, 4):
        ids[h] = -1
    if b >= 0:
        ids[1] = I.load(proxies + b)
    elif -1 - b < triangles:
        for h in cutlass.range_constexpr(3):
            ids[1 + h] = I.load(I.load(Field.surface_tri_indices) + 3 * (-1 - b) + h)
    else:
        ids[1] = -1 - b - triangles


@common_kernel
@cute.jit
def contact_point(
    w: int | Integer,
    v: int | Integer,
    soft: int | Integer,
    dofs: int | Integer,
    trial: GMemRead[F32],
    points: GMemRead[F32] | None,
    point: CuteTensorLike,
    local: CuteTensorLike,
) -> None:
    for k in cutlass.range_constexpr(3):
        point[k], local[k] = trial.load((w, v, k)), 0.0
    if cutlass.const_expr(dofs == 12):
        assert points is not None
        if v >= soft:
            for k in cutlass.range_constexpr(3):
                local[k] = points.load((v - soft, k, w))


@common_kernel
@cute.jit
def mesh_witness(
    w: int | Integer,
    v: int | Integer,
    soft: int | Integer,
    dofs: int | Integer,
    analytic: bool,
    trial: GMemRead[F32],
    points: GMemRead[F32] | None,
    pose: GMemRead[F32] | None,
    data: GMemRead[F32],
    slot: int | Integer,
    corner: int | Integer,
    point: CuteTensorLike,
    local: CuteTensorLike,
    pose_extent: int | Integer,
) -> None:
    contact_point(w, v, soft, dofs, trial, points, point, local)
    if cutlass.const_expr(analytic):
        assert pose is not None
        owner = cutlass.Int32(data.load((w, 16 + corner, slot))) - 1
        if owner >= 0:
            for k in cutlass.range_constexpr(3):
                local[k] = data.load((w, 20 + 3 * corner + k, slot))
            transform_point(pose, w, owner, local, point, pose_extent, dofs == 12)


@common_kernel
@cute.jit
def plane_witness(
    w: int | Integer,
    v: int | Integer,
    soft: int | Integer,
    dofs: int | Integer,
    analytic: bool,
    trial: GMemRead[F32],
    points: GMemRead[F32] | None,
    pose: GMemRead[F32] | None,
    integers: GMemRead[I32],
    state: GMemRead[F32],
    p: int | Integer,
    point: CuteTensorLike,
    local: CuteTensorLike,
    prior: GMemRead[F32] | None = None,
    previous: CuteTensorLike | None = None,
    pose_extent: int | Integer = 0,
    prior_extent: int | Integer = 0,
) -> None:
    contact_point(w, v, soft, dofs, trial, points, point, local)
    if cutlass.const_expr(analytic):
        assert pose is not None
        soft_active = v >= soft and state.load((p, v, 7, w)) > 0
        if soft_active:
            owner = integers.load((w, integers.load((w, Field.vertex_body)) + v))
            for k in cutlass.range_constexpr(3):
                local[k] = state.load((p, v, 4 + k, w))
            transform_point(pose, w, owner, local, point, pose_extent, dofs == 12)
            if cutlass.const_expr(prior is not None):
                assert prior is not None and previous is not None
                transform_point(
                    prior, w, owner, local, previous, prior_extent, dofs == 12
                )
