"""Witness evaluation on the shared collision geometry."""

from __future__ import annotations

from cutlass.cute import Boolean, Float, Integer
from kCuteDSL.core import GMemRead, common_kernel
from kCuteDSL.dsl import cute, cutlass
from kCuteDSL.types import F32, I32, CuteTensorLike

from enjade.backend.views.common import local_arrays
from enjade.core.fields.spec import Field
from enjade.core.geometry.distance.common import pair_distance
from enjade.core.geometry.features.common import geometry_support
from enjade.core.geometry.features.components import (
    ContactGeometryData,
    PackedPoseWindow,
    PackedPositionWindow,
    ShapeStateData,
)
from enjade.core.geometry.features.spec import ShapeTableSpec
from enjade.core.geometry.simplex.common import CanonicalFeature, mesh_ids, mesh_weights
from enjade.core.layout.body_math.common import (
    inverse_frame,
    pair_ownership,
    pose_matrix,
)


@common_kernel
@cute.jit
def canonical_distance(
    state: ShapeStateData,
    result: CuteTensorLike,
    flags: CuteTensorLike,
    row: int | Integer,
    a: int | Integer,
    b: int | Integer,
    normals: CuteTensorLike | None,
    canonical: CanonicalFeature,
) -> None:

    # Recompute the witness on each reduced carrier so hash insertion order
    # cannot select the normal or material point. Dimension only decreases.
    key, ids = canonical[2], canonical[3]
    refine = cutlass.Boolean(True)
    while refine:
        carrier = cutlass.Int32(key[1])
        pair_distance(state, result, flags, row, 0, a, b, normals, ids, canonical)
        refine = b < 0 and flags[row, 0, 0] == 1 and key[1] < carrier


@common_kernel
@cute.jit
def primitive_distance(
    w: int | Integer,
    a: int | Integer,
    b: int | Integer,
    result_geometry: ContactGeometryData,
    feature: CuteTensorLike | None = None,
    *,
    mesh_support: bool = True,
    extended: bool = True,
    source_integers: GMemRead[I32],
    source_scalars: GMemRead[F32],
    source_positions: GMemRead[F32],
    source_pose: GMemRead[F32],
    body_count: int | Integer,
    pose_extent: int | Integer,
) -> None:

    ids, weights, normal = (
        result_geometry.ids,
        result_geometry.weights,
        result_geometry.normal,
    )
    points, distance, status = (
        result_geometry.points,
        result_geometry.distance,
        result_geometry.status,
    )
    key = result_geometry.key
    I = source_integers.slice((w, None))
    F = source_scalars.slice((w, None))
    Pose: GMemRead[F32] = GMemRead(
        PackedPoseWindow(ShapeTableSpec(1), source_pose, w, body_count, pose_extent),
        alignment_bytes=4,
    )
    Positions: GMemRead[F32] = GMemRead(
        PackedPositionWindow(ShapeTableSpec(3), source_positions, w),
        alignment_bytes=4,
    )
    shape_state = ShapeStateData.from_packed(
        I, F, Pose, pose_extent, positions=Positions, extended=extended
    )
    Shapes, Triangles = shape_state.shapes, shape_state.triangles
    result = cute.make_rmem_tensor(cute.make_layout((1, 1, 7)), cutlass.Float32)
    flags = cute.make_rmem_tensor(cute.make_layout((1, 1, 2)), cutlass.Int32)
    normals = cute.make_rmem_tensor(cute.make_layout((1, 1, 3)), cutlass.Float32)
    if cutlass.const_expr(key is not None and feature is None):
        assert key is not None
        geometry_support(
            w,
            2,
            a,
            b,
            key,
            source_integers=source_integers,
        )
    if cutlass.const_expr(key is not None and mesh_support):
        assert key is not None and ids is not None
        canonical_distance(
            shape_state,
            result,
            flags,
            0,
            a,
            b,
            normals,
            (source_integers, w, key, ids, weights),
        )
    else:
        carrier = None
        if cutlass.const_expr(key is not None):
            assert key is not None and ids is not None
            carrier = (source_integers, w, key, ids, weights)
        pair_distance(
            shape_state,
            result,
            flags,
            0,
            0,
            a,
            b,
            normals,
            feature,
            carrier,
            mesh_support,
        )
    assert points is not None and distance is not None and status is not None
    status[0] = flags[0, 0, 0]
    distance[0] = result[0, 0, 0]
    for k in cutlass.range_constexpr(3):
        normal[k] = normals[0, 0, k]
    for h in cutlass.range_constexpr(4):
        if cutlass.const_expr(key is None):
            weights[h] = 0.0
        for k in cutlass.range_constexpr(3):
            points[h, k] = 0.0
    if cutlass.const_expr(key is None):
        weights[0], weights[1] = 1.0, -1.0
    for side in cutlass.range_constexpr(2):
        shape = a if side == 0 else b
        if shape >= 0:
            body = Shapes.load(shape, 1)
            R, inverse = local_arrays(2, (3, 3))
            pose_matrix(Pose, 0, body, R, pose_extent)
            if pose_extent == 12:
                (valid,) = local_arrays(1, (1,), cutlass.Int32)
                inverse_frame(R, inverse, valid)
                if valid[0] == 0:
                    status[0] = 3
            else:
                for i in cutlass.range_constexpr(3):
                    for j in cutlass.range_constexpr(3):
                        inverse[i, j] = R[j, i]
            for k in cutlass.range_constexpr(3):
                points[side, k] = 0.0
                for j in cutlass.range_constexpr(3):
                    points[side, k] += inverse[k, j] * (
                        result[0, 0, 1 + 3 * side + j] - Pose.load((0, body, j))
                    )
    if cutlass.const_expr(key is None):
        lane_active = b < 0
        if lane_active:
            (witness,) = local_arrays(1)
            for k in cutlass.range_constexpr(3):
                witness[k] = result[0, 0, 4 + k]
            if cutlass.const_expr(feature is not None):
                assert feature is not None
                mesh_weights(Positions, 0, feature, weights, witness)
            elif -1 - b < shape_state.triangle_count:
                assert Triangles is not None
                (face,) = local_arrays(1, (4,), cutlass.Int32)
                for h in cutlass.range_constexpr(3):
                    face[h + 1] = Triangles.load(-1 - b, h)
                mesh_weights(Positions, 0, face, weights, witness)


@common_kernel
@cute.jit
def mesh_eligible(
    integers: GMemRead[I32],
    kind: int | Integer,
    ids: CuteTensorLike,
    ownership: CuteTensorLike,
) -> bool | Boolean:
    pair_ownership(integers, ids, ownership)
    a, b, c, d = (ids[0], ids[1], ids[2], ids[3])
    valid = ownership[0] == 0 and a != c and (a != d)
    mask = integers.load(Field.collision_vertex_mask)
    if mask != 0:
        for k in cutlass.range_constexpr(4):
            valid = valid and integers.load(mask + ids[k]) != 0
    width = integers.load(Field.section_width)
    if width > 0:
        start, end = (
            integers.load(Field.section_start),
            integers.load(Field.section_end),
        )
        if a >= start and a < end and (c >= start) and (c < end):
            ra, rc = ((a - start) // width, (c - start) // width)
            rb, rd = ((b - start) // width, (d - start) // width)
            if kind == 0:
                valid = valid and (not (ra == rb and ra == rc and (ra == rd)))
            else:
                valid = valid and (
                    not (
                        ra == rb
                        and (ra == rc or ra == rd)
                        or (rc == rd and (rc == ra or rc == rb))
                    )
                )
    if kind == 0:
        valid = (
            valid and a != b and (c != d or c >= integers.load(Field.soft_vertex_count))
        )
    else:
        valid = valid and a != b and (c != d) and (b != c) and (b != d)
    return valid


@common_kernel
@cute.jit
def prepare_mesh(
    I: GMemRead[I32],
    F: GMemRead[F32],
    positions: GMemRead[F32],
    kind: int | Integer,
    left: int | Integer,
    right: int | Integer,
    ids: CuteTensorLike,
    x: CuteTensorLike,
    radius: float | Float,
    predict: int | Integer | None = None,
) -> tuple[bool | Boolean, int | Integer]:
    """Check a static contact box or the predicted DAT sweep before narrow phase."""
    mesh_ids(I, kind, left, right, ids)
    if cutlass.const_expr(predict is None):
        kind_active = kind == 1
        if kind_active:
            for side in cutlass.range_constexpr(2):
                a, b = (ids[2 * side], ids[2 * side + 1])
                ids[2 * side], ids[2 * side + 1] = (min(a, b), max(a, b))
    (ownership,) = local_arrays(1, (2,), cutlass.Int32)
    valid = mesh_eligible(I, kind, ids, ownership)
    lo, hi = local_arrays(2, (4,))
    for k in cutlass.range_constexpr(3):
        for h in cutlass.range_constexpr(4):
            v = ids[h]
            current = positions.load((v, k))
            x[h, k] = current
            future = current
            if cutlass.const_expr(predict is not None):
                predict_active = predict != 0
                if predict_active:
                    future = F.load(I.load(Field.inertia) + v * 3 + k)
            lo[h], hi[h] = (min(current, future), max(current, future))
        amin, amax = (lo[0], hi[0])
        bmin, bmax = (min(lo[2], lo[3]), max(hi[2], hi[3]))
        if kind == 0:
            bmin, bmax = (min(lo[1], bmin), max(hi[1], bmax))
        else:
            amin, amax = (min(amin, lo[1]), max(amax, hi[1]))
        if cutlass.const_expr(predict is None):
            if amin > bmax + radius or amax < bmin - radius:
                valid = False
        elif max(amin - bmax, bmin - amax) > radius:
            valid = False
    return (valid, ownership[1])
