# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""DAT state, acceptance and finite-pass refinement."""

from __future__ import annotations

from cutlass.cute import Integer
from kCuteDSL.core import GMemRead, GMemWrite, common_kernel
from kCuteDSL.dsl import cute, cutlass
from kCuteDSL.types import F32, I32

from enjade.backend.math.common import cross, dot, nextafter
from enjade.backend.math.spec import LocalTensor
from enjade.backend.views.common import local_arrays
from enjade.core.fields.spec import Field
from enjade.core.fields.spec import ShapeField as S
from enjade.core.geometry.distance.common import (
    local_pair_radius,
    primitive_pair,
    shape_direction,
    vertex_shape,
)
from enjade.core.geometry.features.components import (
    ContactGeometryData,
    PackedPoseWindow,
    ShapeStateData,
)
from enjade.core.geometry.features.spec import ShapeTableSpec
from enjade.core.geometry.queries.common import prepare_mesh, primitive_distance
from enjade.core.geometry.simplex.common import (
    closest_triangle,
    edge_st,
    norm,
    pair_fraction,
    pair_geometry,
    project_pair,
    rigid_support,
    robust_normal,
    segment_projection,
    separating_edge_normal,
    triangle_projection,
    unit,
)
from enjade.solver.hybrid_dat.refinement.common import (
    owner_id,
    pair_bounds,
)
from enjade.solver.hybrid_dat.refinement.spec import DATPairData
from enjade.solver.hybrid_dat.scan.components import ScanRows
from enjade.solver.hybrid_dat.scan.spec import ScanExtents


@common_kernel
@cute.jit
def publish_pair(
    w: int | Integer,
    row: int | Integer,
    pair: DATPairData,
    integers: GMemRead[I32],
    scalars: GMemRead[F32],
    coefficients: GMemWrite[F32],
    active: GMemWrite[I32],
    count: ScanRows,
    previous: GMemRead[F32],
    accepted: GMemWrite[F32],
) -> None:
    assert pair.ids is not None
    "Store the row once and index pairs that limit the initial motion."
    I = integers.slice((w, None))
    base = I.load(Field.dat_candidates) + 5 * row
    count.record(w, base, pair.kind)
    for h in cutlass.range_constexpr(4):
        count.record(w, base + 1 + h, pair.ids[h])
        coefficients.store(pair.gaps[h], (w, row, h))
        coefficients.store(pair.coefficients[h], (w, row, 4 + h))
    owners = pair.owners
    enabled = cutlass.Boolean(True)
    if I.load(Field.rigid_dat_disabled) != 0:
        for h in cutlass.range_constexpr(4):
            if owners[h] >= I.load(Field.vertex_count):
                enabled = False
    if enabled:
        (bounds,) = local_arrays(1, (4,))
        pair_bounds(w, pair, bounds, integers, scalars, previous)
        changed = cutlass.Boolean(False)
        for h in cutlass.range_constexpr(4):
            if bounds[h] < 1.0:
                changed = True
                accepted.store(bounds[h], (w, owners[h]))
        if changed:
            slot = count.activate(w)
            active.store(row, (w, slot))


@common_kernel
@cute.jit
def direction(
    world: int | Integer,
    pair: DATPairData,
    arg_body_curve: GMemRead[F32],
    arg_integration_displacement: GMemRead[F32],
    arg_iteration_Previous: GMemRead[F32],
    ext: ScanExtents,
) -> None:
    assert pair.ids is not None and pair.geometry is not None
    w = world
    n = ext.vertices
    bodies = ext.owners - n
    kind, ids, owners = (pair.kind, pair.ids, pair.owners)
    normal, c = (pair.geometry, pair.coefficients)
    D, Curve = (arg_integration_displacement, arg_body_curve)
    for h in cutlass.range_constexpr(4):
        sign = 1.0 if (h == 0 if kind == 0 else h < 2) else -1.0
        value = cutlass.Float32(0)
        for k in cutlass.range_constexpr(3):
            velocity = cutlass.Float32(D.load((w, ids[h], k)))
            if bodies > 0 and owners[h] >= n:
                velocity = Curve.load((w, ids[h], k))
            value = cute.math.fma(
                sign * normal[k], velocity, value, rounding=cute.math.RoundingMode.DOWN
            )
        if bodies > 0 and owners[h] >= n:
            curve_active = cutlass.Float32(Curve.load((w, ids[h], 3))) > 0
            if curve_active:
                squared = cutlass.Float32(0)
                for k in cutlass.range_constexpr(3):
                    squared = cute.math.fma(
                        normal[k],
                        normal[k],
                        squared,
                        rounding=cute.math.RoundingMode.UP,
                    )
                norm = cute.math.sqrt(squared, rounding=cute.math.RoundingMode.UP)
                remainder = cute.math.mul(
                    0.5 * norm,
                    Curve.load((w, ids[h], 3)),
                    rounding=cute.math.RoundingMode.UP,
                )
                value = cute.math.add(
                    value, -remainder, rounding=cute.math.RoundingMode.DOWN
                )
        c[h] = value


@common_kernel
@cute.jit
def reference_points(
    I: GMemRead[I32], F: GMemRead[F32], ids: LocalTensor, centered: bool
) -> tuple[LocalTensor, LocalTensor, LocalTensor, LocalTensor, LocalTensor]:
    a, b, c, d, origin = local_arrays(5)
    base = I.load(Field.reference)
    for k in cutlass.range_constexpr(3):
        origin[k] = F.load(base + 3 * ids[0] + k) if centered else 0.0
        for h in cutlass.range_constexpr(4):
            (a, b, c, d)[h][k] = F.load(base + 3 * ids[h] + k) - origin[k]
    return (a, b, c, d, origin)


@common_kernel
@cute.jit
def prepare_geometry(
    w: int | Integer,
    pair: DATPairData,
    curve: GMemRead[F32],
    integers: GMemRead[I32],
    displacement: GMemRead[F32],
    scalars: GMemRead[F32],
    status: ScanRows,
    previous: GMemRead[F32],
    ext: ScanExtents,
) -> None:
    assert pair.ids is not None and pair.geometry is not None
    I, F = (integers.slice((w, None)), scalars.slice((w, None)))
    kind, ids = (pair.kind, pair.ids)
    normal, c, gaps = (pair.geometry, pair.coefficients, pair.gaps)
    direction(w, pair, curve, displacement, previous, ext=ext)
    projected, scales = local_arrays(2, (4,))
    length2 = dot(normal, normal)
    unrestricted, repair = (length2 >= 0.5, length2 < 0.5)
    gamma = F.load(I.load(Field.dat_gamma))
    for k in cutlass.range_constexpr(3):
        unrestricted = unrestricted and cute.math.isfinite(normal[k])
    for h in cutlass.range_constexpr(4):
        a, b = (0 if kind == 0 else h // 2, min(h + 1, 3) if kind == 0 else 2 + h % 2)
        gap, scale = project_pair(I, F, ids, normal, a, b, True)
        projected[h], scales[h] = (gap, scale)
        repair = repair or gap < 0
        if (
            cute.math.mul(gap, 1.0 - gamma, rounding=cute.math.RoundingMode.DOWN)
            < 8e-07 * scale
        ):
            gap = cute.math.add(
                gap, -8e-07 * scale, rounding=cute.math.RoundingMode.DOWN
            )
        gaps[h] = gap
        closing = cute.math.add(
            max(-c[a], 0.0), max(-c[b], 0.0), rounding=cute.math.RoundingMode.UP
        )
        budget = cute.math.mul(gamma, gap, rounding=cute.math.RoundingMode.DOWN)
        unrestricted = (
            unrestricted
            and gap >= 0
            and (budget >= closing)
            and cute.math.isfinite(gap)
            and cute.math.isfinite(c[h])
        )
    if not unrestricted:
        if repair:
            p0, p1, p2, p3, origin = reference_points(I, F, ids, True)
            nearest, sep, bary, u, v = local_arrays(5)
            (st,) = local_arrays(1, (2,))
            if kind == 0:
                closest_triangle(p1, p2, p3, p0, nearest, cutlass.Float32, bary)
                sep.store(-nearest.load())
                triangle_projection(p0, p1, p2, p3, bary, sep)
            else:
                scale = F.load(I.load(Field.length_scale))
                edge_st(p0, p1, p2, p3, st, 1e-24 * scale * scale, cutlass.Float32)
                nearest.store(p2.load() + (p3.load() - p2.load()) * st[1])
                sep.store(p1.load() * st[0] - nearest.load())
                segment_projection(p0, p1, p2, p3, st, sep)
            length = norm(sep)
            valid_length = cutlass.Boolean(
                length >= 1e-14 * F.load(I.load(Field.length_scale))
            )
            for k in cutlass.range_constexpr(3):
                normal[k] = cutlass.Float32(sep[k] / max(length, 1e-30))
            invalid = cutlass.Boolean(not valid_length)
            for h in cutlass.range_constexpr(4):
                if kind != 0 or h < 3:
                    a, b = (
                        0 if kind == 0 else h // 2,
                        min(h + 1, 3) if kind == 0 else 2 + h % 2,
                    )
                    value, _ = project_pair(I, F, ids, normal, a, b, False)
                    invalid = invalid or value < -8e-07 * scales[h]
            if invalid:
                if kind == 0:
                    (face,) = local_arrays(1, (3,), cutlass.Float32)
                    for k in cutlass.range_constexpr(3):
                        u[k] = p2[k] - p1[k]
                        v[k] = p3[k] - p1[k]
                    cross(u, v, face)
                    face_length, side_value = (norm(face), -dot(face, p1))
                    scale = F.load(I.load(Field.length_scale))
                    if face_length > 1e-14 * scale * scale and abs(side_value) > 0:
                        valid_length = True
                        for k in cutlass.range_constexpr(3):
                            normal[k] = (
                                face[k] if side_value >= 0 else -face[k]
                            ) / face_length
                else:
                    points = cute.make_rmem_tensor(
                        cute.make_layout((4, 3)), cutlass.Float32
                    )
                    (candidate,) = local_arrays(1, (3,), cutlass.Float32)
                    (valid,) = local_arrays(1, (1,), cutlass.Boolean)
                    for h in cutlass.range_constexpr(4):
                        for k in cutlass.range_constexpr(3):
                            points[h, k] = F.load(
                                I.load(Field.reference) + 3 * ids[h] + k
                            )
                    separating_edge_normal(points, candidate, valid)
                    if valid[0]:
                        valid_length = True
                        for k in cutlass.range_constexpr(3):
                            normal[k] = candidate[k]
            for k in cutlass.range_constexpr(3):
                pair.geometry[3 + k] = nearest[k] + origin[k]
                pair.geometry[6 + k] = sep[k]
            if not valid_length:
                status.flag(w, cutlass.Int32(32))
        for k in cutlass.range_constexpr(3):
            if not cute.math.isfinite(normal[k]):
                status.flag(w, cutlass.Int32(32))
        if repair:
            direction(w, pair, curve, displacement, previous, ext=ext)
        for h in cutlass.range_constexpr(4):
            a = 0 if kind == 0 else h // 2
            b = min(h + 1, 3) if kind == 0 else 2 + h % 2
            value = cutlass.Float32(projected[h])
            if repair:
                value, _ = project_pair(I, F, ids, normal, a, b, True)
            if value < -8e-07 * scales[h]:
                status.flag(w, cutlass.Int32(32))
            if (
                value * (1.0 - cutlass.Float32(F.load(I.load(Field.dat_gamma))))
                < 8e-07 * scales[h]
            ):
                value = max(cutlass.Float32(0), value - 8e-07 * scales[h])
            gaps[h] = cutlass.Float32(value)


@common_kernel
@cute.jit
def reference(
    I: GMemRead[I32],
    F: GMemRead[F32],
    kind: int,
    ids: LocalTensor,
    geometry: LocalTensor,
    centered: bool,
) -> None:
    a, b, c, d, origin = reference_points(I, F, ids, centered)
    first, second, sep, normal = local_arrays(4)
    (st,) = local_arrays(1, (2,))
    if kind == 0:
        closest_triangle(b, c, d, a, second)
        first.store(a.load())
    else:
        edge_st(a, b, c, d, st, epsilon=0.0 if centered else 1e-06)
        first.store(a.load() + (b.load() - a.load()) * st[0])
        second.store(c.load() + (d.load() - c.load()) * st[1])
    sep.store(first.load() - second.load())
    length = norm(sep)
    if cutlass.const_expr(centered):
        inverse = cutlass.Float32(1.0) / max(length, cutlass.Float32(1e-30))
        normal.store(sep.load() * inverse)
    elif length < 1e-12:
        if kind == 0:
            for k in cutlass.range_constexpr(3):
                normal[k], second[k] = (0.0, first[k])
        else:
            robust_normal(a, b, c, d, normal)
            second.store(first.load() * 0.5 + second.load() * 0.5)
    else:
        unit(sep, normal)
    for k in cutlass.range_constexpr(3):
        geometry[k], geometry[k + 3], geometry[k + 6] = (
            normal[k],
            second[k] + origin[k],
            sep[k],
        )
    geometry[9] = cutlass.Float32(length < 1e-12)


@common_kernel
@cute.jit
def emit_pair(
    world: int | Integer,
    kind: int,
    left: int | Integer,
    right: int | Integer,
    analytic: bool,
    mesh_support: bool,
    extended: bool,
    predict: Integer,
    compact: Integer,
    arg_body_anchor: GMemRead[F32],
    arg_body_curve: GMemRead[F32],
    arg_body_motion: GMemRead[F32],
    arg_candidates_Active: GMemWrite[I32],
    arg_candidates_Coefficients: GMemWrite[F32],
    arg_candidates_Geometry: GMemWrite[F32],
    arg_candidates_I: GMemRead[I32],
    arg_integration_displacement: GMemRead[F32],
    arg_integration_positions: GMemRead[F32],
    arg_integration_scalars: GMemRead[F32],
    arg_integration_settings: GMemRead[F32],
    arg_integration_status: ScanRows,
    arg_iteration_Next: GMemWrite[F32],
    arg_iteration_Previous: GMemRead[F32],
    arg_search_data_search_motion: GMemRead[F32],
    ext: ScanExtents,
) -> None:
    "Queue filtering already checked rest distance; only current geometry lives here."
    I = arg_candidates_I.slice((world, None))
    F = arg_integration_scalars.slice((world, None))
    bodies = ext.owners - ext.vertices
    shape = cutlass.Boolean(False)
    if analytic and kind == 0:
        sa = vertex_shape(I, left)
        sb = vertex_shape(I, I.load(I.load(Field.surface_tri_indices) + 3 * right))
        shape = sa >= 0 or sb >= 0
    if analytic and shape:
        emit_primitive(
            world,
            left,
            right,
            compact,
            arg_integration_settings,
            mesh_support,
            extended,
            arg_body_anchor=arg_body_anchor,
            arg_body_curve=arg_body_curve,
            arg_body_motion=arg_body_motion,
            arg_candidates_Active=arg_candidates_Active,
            arg_candidates_Coefficients=arg_candidates_Coefficients,
            arg_candidates_Geometry=arg_candidates_Geometry,
            arg_candidates_I=arg_candidates_I,
            arg_integration_displacement=arg_integration_displacement,
            arg_integration_positions=arg_integration_positions,
            arg_integration_scalars=arg_integration_scalars,
            arg_integration_status=arg_integration_status,
            arg_iteration_Next=arg_iteration_Next,
            arg_iteration_Previous=arg_iteration_Previous,
            ext=ext,
        )
    else:
        cap = ext.capacity
        (ids,) = local_arrays(1, (4,), cutlass.Int32)
        (x,) = local_arrays(1, (4, 3))
        radius = local_pair_radius(
            kind,
            left,
            right,
            I,
            arg_search_data_search_motion,
            world,
            cutlass.Float32(arg_integration_settings.load((world, 1))),
        )
        valid, soft_pair = prepare_mesh(
            I,
            F,
            arg_integration_positions.slice((world, None, None)),
            kind,
            left,
            right,
            ids,
            x,
            radius,
            predict,
        )
        if valid:
            (weights,) = local_arrays(1, (4,), cutlass.Float32)
            (normal,) = local_arrays(1, (3,), cutlass.Float32)
            (distance,) = local_arrays(1, (1,), cutlass.Float32)
            pair_geometry(
                kind, x, weights, normal, distance, F.load(I.load(Field.dat_eps))
            )
            if distance[0] < radius or predict != 0:
                row = arg_integration_status.reserve_warp(world)
                if row < cap:
                    (prepared,) = local_arrays(1, (10,), cutlass.Float32)
                    if bodies > 0 and soft_pair == 0:
                        reference(I, F, kind, ids, prepared, True)
                    else:
                        reference(I, F, kind, ids, prepared, False)
                    (owners,) = local_arrays(1, (4,), cutlass.Int32)
                    c, gaps = local_arrays(2, (4,))
                    for h in cutlass.range_constexpr(4):
                        owners[h] = owner_id(
                            arg_candidates_I, world, ids[h], ext.vertices, ext.owners
                        )
                    pair = DATPairData(kind, c, gaps, owners, ids, prepared)
                    prepare_geometry(
                        world,
                        pair,
                        arg_body_curve,
                        arg_candidates_I,
                        arg_integration_displacement,
                        arg_integration_scalars,
                        arg_integration_status,
                        arg_iteration_Previous,
                        ext=ext,
                    )
                    for k in cutlass.range_constexpr(10):
                        arg_candidates_Geometry.store(prepared[k], (world, row, k))
                    publish_pair(
                        world,
                        row,
                        pair,
                        arg_candidates_I,
                        arg_integration_scalars,
                        arg_candidates_Coefficients,
                        arg_candidates_Active,
                        arg_integration_status,
                        arg_iteration_Previous,
                        arg_iteration_Next,
                    )
                else:
                    arg_integration_status.flag(world, cutlass.Int32(1))


@common_kernel
@cute.jit
def primitive_coefficients(
    world: int | Integer,
    a: int | Integer,
    b: int | Integer,
    normal: LocalTensor,
    ids: LocalTensor,
    owners: LocalTensor,
    c: LocalTensor,
    gaps: LocalTensor,
    valid: LocalTensor,
    kind: LocalTensor,
    support: LocalTensor,
    arg_body_anchor: GMemRead[F32],
    arg_body_curve: GMemRead[F32],
    arg_body_motion: GMemRead[F32],
    arg_candidates_I: GMemRead[I32],
    arg_integration_displacement: GMemRead[F32],
    arg_integration_positions: GMemRead[F32],
    arg_integration_scalars: GMemRead[F32],
    arg_iteration_Next: GMemWrite[F32],
    ext: ScanExtents,
) -> None:
    w = world
    I = arg_candidates_I.slice((w, None))
    F = arg_integration_scalars.slice((w, None))
    Q = arg_integration_positions.slice((w, None, None))
    BodyPose, BodyMotion = (arg_body_anchor, arg_body_motion)
    D, Curve = (arg_integration_displacement, arg_body_curve)
    meta = I.load(Field.shape_geometry)
    Pose: GMemRead[F32] = GMemRead(
        PackedPoseWindow(ShapeTableSpec(1), BodyPose, w, ext.bodies, ext.width),
        alignment_bytes=4,
    )
    Motion: GMemRead[F32] = GMemRead(
        PackedPoseWindow(
            ShapeTableSpec(1), BodyMotion, w, ext.bodies, ext.motion_width
        ),
        alignment_bytes=4,
    )
    shape_state = ShapeStateData.from_packed(I, F, Pose, ext.width, motion=Motion)
    Shapes = shape_state.shapes
    origin, neg, pa, pb = local_arrays(4, (3,), cutlass.Float32)
    for k in cutlass.range_constexpr(3):
        origin[k] = Pose.load((0, Shapes.load(a, 1), k))
        neg[k] = -normal[k]
        pb[k] = cutlass.Float32(0.0)
    rigid_support(shape_state, 0, a, neg, origin, pa)
    ids[0] = I.load(I.load(meta + S.proxies) + a)
    c[0] = shape_direction(shape_state, 0, a, normal)
    kind[0] = 0
    if b >= 0:
        kind[0] = 1
        ids[1], c[1] = (ids[0], c[0])
        ids[2] = I.load(I.load(meta + S.proxies) + b)
        ids[3] = ids[2]
        coefficient = shape_direction(shape_state, 0, b, neg)
        c[2], c[3] = (coefficient, coefficient)
        rigid_support(shape_state, 0, b, normal, origin, pb)
    else:
        for h in cutlass.range_constexpr(3):
            vertex = cutlass.Int32(-1 - b - I.load(meta + S.triangles))
            if -1 - b < I.load(meta + S.triangles):
                vertex = I.load(I.load(Field.surface_tri_indices) + 3 * (-1 - b) + h)
            ids[1 + h] = vertex
            body = I.load(I.load(Field.vertex_body) + vertex)
            value = cutlass.Float32(0)
            norm2 = cutlass.Float32(0)
            for k in cutlass.range_constexpr(3):
                velocity = (
                    Curve.load((w, vertex, k)) if body >= 0 else D.load((w, vertex, k))
                )
                value = cute.math.fma(
                    -normal[k], velocity, value, rounding=cute.math.RoundingMode.DOWN
                )
                norm2 = cute.math.fma(
                    normal[k], normal[k], norm2, rounding=cute.math.RoundingMode.UP
                )
            if body >= 0:
                normal_length = nextafter(
                    cute.math.sqrt(norm2), cutlass.Float32(float("inf"))
                )
                curvature = cute.math.mul(
                    0.5, normal_length, rounding=cute.math.RoundingMode.UP
                )
                curvature = cute.math.mul(
                    curvature,
                    Curve.load((w, vertex, 3)),
                    rounding=cute.math.RoundingMode.UP,
                )
                value = cute.math.add(
                    value, -curvature, rounding=cute.math.RoundingMode.DOWN
                )
            c[1 + h] = value
    for k in cutlass.range_constexpr(3):
        support[0, k] = pa[k] + origin[k]
        support[1, k] = pb[k] + origin[k] if b >= 0 else cutlass.Float32(0.0)
    for h in cutlass.range_constexpr(4):
        if b < 0:
            for k in cutlass.range_constexpr(3):
                pb[k] = Q.load((ids[1 + min(h, 2)], k)) - origin[k]
        gap = cutlass.Float32(-F.load(I.load(Field.collision_thickness) + ids[0]))
        if b < 0:
            gap -= F.load(I.load(Field.collision_thickness) + ids[1 + min(h, 2)])
        else:
            gap -= F.load(I.load(Field.collision_thickness) + ids[2])
        scale = cutlass.Float32(F.load(I.load(Field.length_scale)))
        for k in cutlass.range_constexpr(3):
            gap = cute.math.fma(
                normal[k], pa[k], gap, rounding=cute.math.RoundingMode.DOWN
            )
            gap = cute.math.fma(
                -normal[k], pb[k], gap, rounding=cute.math.RoundingMode.DOWN
            )
            scale = max(
                scale,
                max(
                    nextafter(abs(pa[k] + origin[k]), cutlass.Float32(float("inf"))),
                    nextafter(abs(pb[k] + origin[k]), cutlass.Float32(float("inf"))),
                ),
            )
        valid[0] = (
            valid[0]
            and gap >= -8e-07 * scale
            and (abs(gap) < cutlass.Float32(float("inf")))
            and (abs(c[h]) < cutlass.Float32(float("inf")))
        )
        gaps[h] = max(
            0.0, cute.math.fma(-8e-07, scale, gap, rounding=cute.math.RoundingMode.DOWN)
        )
        owners[h] = owner_id(arg_candidates_I, w, ids[h], ext.vertices, ext.owners)


@common_kernel
@cute.jit
def emit_primitive(
    world: int | Integer,
    left: int | Integer,
    right: int | Integer,
    compact: Integer,
    settings: GMemRead[F32],
    mesh_support: bool,
    extended: bool,
    arg_body_anchor: GMemRead[F32],
    arg_body_curve: GMemRead[F32],
    arg_body_motion: GMemRead[F32],
    arg_candidates_Active: GMemWrite[I32],
    arg_candidates_Coefficients: GMemWrite[F32],
    arg_candidates_Geometry: GMemWrite[F32],
    arg_candidates_I: GMemRead[I32],
    arg_integration_displacement: GMemRead[F32],
    arg_integration_positions: GMemRead[F32],
    arg_integration_scalars: GMemRead[F32],
    arg_integration_status: ScanRows,
    arg_iteration_Next: GMemWrite[F32],
    arg_iteration_Previous: GMemRead[F32],
    ext: ScanExtents,
) -> None:
    I = arg_candidates_I.slice((world, None))
    (pair,) = local_arrays(1, (2,), cutlass.Int32)
    primitive_pair(I, left, right, pair)
    (weights,) = local_arrays(1, (4,), cutlass.Float32)
    (normal,) = local_arrays(1, (3,), cutlass.Float32)
    (distance,) = local_arrays(1, (1,), cutlass.Float32)
    points = cute.make_rmem_tensor(cute.make_layout((4, 3)), cutlass.Float32)
    (status,) = local_arrays(1, (1,), cutlass.Int32)
    primitive_distance(
        world,
        pair[0],
        pair[1],
        ContactGeometryData(None, weights, normal, points, distance, status, None),
        mesh_support=mesh_support,
        extended=extended,
        source_integers=arg_candidates_I,
        source_scalars=arg_integration_scalars,
        source_positions=arg_integration_positions,
        source_pose=arg_body_anchor,
        body_count=ext.bodies,
        pose_extent=ext.width,
    )
    ids, owners = local_arrays(2, (4,), cutlass.Int32)
    c, gaps = local_arrays(2, (4,))
    support = cute.make_rmem_tensor(cute.make_layout((2, 3)), cutlass.Float32)
    (valid,) = local_arrays(1, (1,), cutlass.Boolean)
    (kind,) = local_arrays(1, (1,), cutlass.Int32)
    valid[0] = status[0] == 1
    if valid[0]:
        primitive_coefficients(
            world,
            pair[0],
            pair[1],
            normal,
            ids,
            owners,
            c,
            gaps,
            valid,
            kind,
            support,
            arg_body_anchor=arg_body_anchor,
            arg_body_curve=arg_body_curve,
            arg_body_motion=arg_body_motion,
            arg_candidates_I=arg_candidates_I,
            arg_integration_displacement=arg_integration_displacement,
            arg_integration_positions=arg_integration_positions,
            arg_integration_scalars=arg_integration_scalars,
            arg_iteration_Next=arg_iteration_Next,
            ext=ext,
        )
    keep = cutlass.Boolean(True)
    if valid[0] and compact != 0 and (kind[0] == 1):
        F = arg_integration_scalars.slice((world, None))
        gamma = F.load(I.load(Field.dat_gamma))
        margin = max(settings.load((world, 0)), settings.load((world, 1)))
        keep = not (
            gaps[0] > margin
            and pair_fraction(c[0], c[2], gaps[0] - margin, 0.0, 0.0, gamma) == 1.0
        )
    if not valid[0]:
        arg_integration_status.flag(world, cutlass.Int32(32))
    elif keep:
        row = arg_integration_status.reserve(world)
        if row < ext.capacity:
            if compact == 2:
                arg_integration_status.publish(world, row + 1)
            for k in cutlass.range_constexpr(3):
                arg_candidates_Geometry.store(normal[k], (world, row, k))
                arg_candidates_Geometry.store(support[0, k], (world, row, 3 + k))
                arg_candidates_Geometry.store(support[1, k], (world, row, 6 + k))
            arg_candidates_Geometry.store(cutlass.Float32(0.0), (world, row, 9))
            publish_pair(
                world,
                row,
                DATPairData(kind[0], c, gaps, owners, ids),
                arg_candidates_I,
                arg_integration_scalars,
                arg_candidates_Coefficients,
                arg_candidates_Active,
                arg_integration_status,
                arg_iteration_Previous,
                arg_iteration_Next,
            )
        else:
            arg_integration_status.flag(world, cutlass.Int32(1))
