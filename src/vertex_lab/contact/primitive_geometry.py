# ruff: noqa: E741
"""Primitive algebra called inside the ordinary candidate/slot kernels."""

import tilelang.language.common as T

from vertex_lab.common.arguments import local_arrays, view, with_fields
from vertex_lab.common.fields import Field
from vertex_lab.common.fields import ShapeField as S
from vertex_lab.contact.arguments import (
    ContactGeometry,
    DatPair,
    ShapeState,
    shape_arrays,
)
from vertex_lab.contact.contact import closest_triangle
from vertex_lab.contact.contact_identity import geometry_support
from vertex_lab.contact.dat_accept import accept_pair, unknown
from vertex_lab.contact.shape import (
    pair_distance,
    rigid_support,
    round_down,
    shape_direction,
)
from vertex_lab.contact.shape_bounds import vertex_shape
from vertex_lab.model.body_math import quaternion_matrix


@T.macro
def primitive_pair(I, left, right, pair, canonical=False):
    """Decode the native VT query identity into its actual geometry pair."""
    a = vertex_shape(I, left)
    v = I[I[Field.surface_tri_indices] + 3 * right]
    b = vertex_shape(I, v)
    pair[0] = a
    pair[1] = T.if_then_else(b >= 0, b, -1 - right)
    if a < 0:
        pair[0] = b
        pair[1] = -1 - I[I[Field.shape_geometry] + S.triangles] - left
    if canonical and pair[1] >= 0 and pair[0] > pair[1]:
        saved = T.alloc_var("int32", init=pair[0])
        pair[0], pair[1] = pair[1], saved


@T.macro
def primitive_ids(I, a, b, ids):
    meta = I[Field.shape_geometry]
    proxies = I[meta + S.proxies]
    triangles = I[meta + S.triangles]
    ids[0] = I[proxies + a]
    for h in T.unroll(1, 4):
        ids[h] = -1
    if b >= 0:
        ids[1] = I[proxies + b]
    elif -1 - b < triangles:
        for h in T.unroll(3):
            ids[1 + h] = I[I[Field.surface_tri_indices] + 3 * (-1 - b) + h]
    else:
        ids[1] = -1 - b - triangles


@T.macro
def primitive_distance(state, w, a, b, result_geometry, feature=None):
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
    I, F, Q, BodyPose = state.integers, state.scalars, state.positions, state.pose
    meta = I[Field.shape_geometry]
    geometry = shape_arrays(I, F, meta, "shapes", "data", "triangles")
    Shapes = geometry.shapes
    Triangles = geometry.triangles
    Pose = view(
        BodyPose,
        (1, BodyPose.shape[1], 7),
        offset=w * BodyPose.shape[1] * 7,
        dtype="float32",
    )
    Positions = view(Q, (1, Q.shape[0], 3), dtype="float32")
    shape_state = ShapeState(geometry, Pose, Positions)
    result = T.alloc_local((1, 1, 7), "float32")
    flags = T.alloc_local((1, 1, 2), "int32")
    normals = T.alloc_local((1, 1, 3), "float32")
    if key is not None and feature is None:
        geometry_support(I, 2, a, b, key)
    pair_distance(
        shape_state,
        result,
        flags,
        0,
        0,
        a,
        b,
        1e-7 * F[I[Field.length_scale]],
        normals,
        feature,
        None if key is None else (I, key, ids, weights),
    )
    status[0] = flags[0, 0, 0]
    distance[0] = result[0, 0, 0]
    for k in T.unroll(3):
        normal[k] = normals[0, 0, k]
    for h in T.unroll(4):
        if key is None:
            weights[h] = 0
        for k in T.unroll(3):
            points[h, k] = 0
    if key is None:
        weights[0], weights[1] = 1, -1
    for side in T.unroll(2):
        shape = a if side == 0 else b
        if shape >= 0:
            body = Shapes[shape, 1]
            quat = T.alloc_local((4,), "float32")
            R = T.alloc_local((3, 3), "float32")
            for k in T.unroll(4):
                quat[k] = Pose[0, body, 3 + k]
            quaternion_matrix(quat, R)
            for k in T.unroll(3):
                points[side, k] = 0
                for j in T.unroll(3):
                    points[side, k] += R[j, k] * (
                        result[0, 0, 1 + 3 * side + j] - Pose[0, body, j]
                    )
    if key is None:
        if b < 0 and (
            (-1 - b < Triangles.shape[0]) if feature is None else (feature[3] >= 0)
        ):
            target, aa, bb, cc, closest, bary = local_arrays(6, (3,), "float32")
            for k in T.unroll(3):
                origin = Q[Triangles[-1 - b, 0] if feature is None else feature[1], k]
                aa[k] = 0
                bb[k] = (
                    Q[Triangles[-1 - b, 1] if feature is None else feature[2], k]
                    - origin
                )
                cc[k] = (
                    Q[Triangles[-1 - b, 2] if feature is None else feature[3], k]
                    - origin
                )
                target[k] = result[0, 0, 4 + k] - origin
            closest_triangle(aa, bb, cc, target, closest, bary=bary)
            for h in T.unroll(3):
                weights[1 + h] = -bary[h]

        elif feature is not None and b < 0 and feature[2] >= 0:
            numerator = T.alloc_var("float32", init=0)
            denominator = T.alloc_var("float32", init=0)
            for k in T.unroll(3):
                edge = Q[feature[2], k] - Q[feature[1], k]
                numerator += (result[0, 0, 4 + k] - Q[feature[1], k]) * edge
                denominator += edge * edge
            t = T.min(1.0, T.max(0.0, numerator / T.max(denominator, 1e-30)))
            weights[1], weights[2] = -(1 - t), -t


@T.macro
def primitive_coefficients(
    state, acceptance, a, b, normal, ids, owners, c, gaps, valid, kind, w
):
    I, F, Q = state.integers, state.scalars, state.positions
    BodyPose, BodyMotion = state.pose, state.motion
    D, Curve = acceptance.proposal, acceptance.curve
    meta = I[Field.shape_geometry]
    geometry = shape_arrays(I, F, meta, "shapes", "data", "vertices")
    Shapes = geometry.shapes
    Pose = view(
        BodyPose,
        (1, BodyPose.shape[1], 7),
        offset=w * BodyPose.shape[1] * 7,
        dtype="float32",
    )
    Motion = view(
        BodyMotion,
        (1, BodyMotion.shape[1], 6),
        offset=w * BodyMotion.shape[1] * 6,
        dtype="float32",
    )
    Radii = shape_arrays(I, F, meta, "radii").radii
    shape_state = ShapeState(with_fields(geometry, radii=Radii), Pose, motion=Motion)
    origin, neg, pa, pb = local_arrays(4, (3,), "float32")
    coefficient = T.alloc_local((1,), "float32")
    for k in T.unroll(3):
        origin[k] = Pose[0, Shapes[a, 1], k]
        neg[k] = -normal[k]
    rigid_support(shape_state, 0, a, neg, origin, pa)
    shape_direction(shape_state, 0, a, normal, coefficient)
    ids[0] = I[I[meta + S.proxies] + a]
    c[0] = coefficient[0]
    kind[0] = 0
    if b >= 0:
        kind[0] = 1
        ids[1], c[1] = ids[0], c[0]
        ids[2] = I[I[meta + S.proxies] + b]
        ids[3] = ids[2]
        shape_direction(shape_state, 0, b, neg, coefficient)
        c[2], c[3] = coefficient[0], coefficient[0]
        rigid_support(shape_state, 0, b, normal, origin, pb)
    else:
        for h in T.unroll(3):
            vertex = T.alloc_var("int32", init=-1 - b - I[meta + S.triangles])
            if -1 - b < I[meta + S.triangles]:
                vertex = I[I[Field.surface_tri_indices] + 3 * (-1 - b) + h]
            ids[1 + h] = vertex
            body = I[I[Field.vertex_body] + vertex]
            value = T.alloc_var("float64", init=0)
            norm2 = T.alloc_var("float64", init=0)
            for k in T.unroll(3):
                velocity = T.if_then_else(
                    body >= 0, Curve[w, vertex, k], D[w, vertex, k]
                )
                value -= T.float64(normal[k]) * T.float64(velocity)
                norm2 += T.float64(normal[k]) * T.float64(normal[k])
            if body >= 0:
                value -= 0.5 * T.sqrt(norm2) * T.float64(Curve[w, vertex, 3])
            c[1 + h] = round_down(value)
    for h in T.unroll(4):
        if b < 0:
            for k in T.unroll(3):
                pb[k] = Q[ids[1 + T.min(h, 2)], k] - origin[k]
        gap = T.alloc_var("float64", init=0)
        scale = T.alloc_var("float64", init=F[I[Field.length_scale]])
        for k in T.unroll(3):
            gap += T.float64(normal[k]) * (T.float64(pa[k]) - T.float64(pb[k]))
            scale = T.max(
                scale,
                T.max(
                    T.abs(T.float64(pa[k]) + origin[k]),
                    T.abs(T.float64(pb[k]) + origin[k]),
                ),
            )
        valid[0] = (
            valid[0]
            and gap >= -8e-7 * scale
            and T.abs(gap) < T.infinity("float64")
            and T.abs(c[h]) < T.infinity("float32")
        )
        gaps[h] = T.max(0.0, round_down(gap - 8e-7 * scale))
        owner = T.alloc_local((1,), "int32")
        unknown(ids[h], I, Q.shape[0], I[Field.body_count], owner)
        owners[h] = owner[0]


@T.macro
def emit_primitive_dat(acceptance, state, left, right, world):
    I, F = state.integers, state.scalars
    pair = T.alloc_local((2,), "int32")
    primitive_pair(I, left, right, pair)
    weights = T.alloc_local((4,), "float32")
    normal = T.alloc_local((3,), "float32")
    distance = T.alloc_local((1,), "float32")
    points = T.alloc_local((4, 3), "float32")
    status = T.alloc_local((1,), "int32")
    primitive_distance(
        state,
        world,
        pair[0],
        pair[1],
        ContactGeometry(None, weights, normal, points, distance, status, None),
    )
    ids = T.alloc_local((4,), "int32")
    owners = T.alloc_local((4,), "int32")
    c = T.alloc_local((4,), "float32")
    gaps = T.alloc_local((4,), "float32")
    valid = T.alloc_local((1,), "bool")
    kind = T.alloc_local((1,), "int32")
    valid[0] = status[0] == 1
    if valid[0]:
        primitive_coefficients(
            state,
            acceptance,
            pair[0],
            pair[1],
            normal,
            ids,
            owners,
            c,
            gaps,
            valid,
            kind,
            world,
        )
    if not valid[0]:
        T.atomic_or(state.count[2], 32)
    else:
        row = T.atomic_add(state.count[0], 1, return_prev=True)
        if row < state.dat_geometry.shape[1]:
            I[I[Field.dat_candidates] + 5 * row] = kind[0]
            for h in T.unroll(4):
                I[I[Field.dat_candidates] + 5 * row + 1 + h] = ids[h]
                acceptance.coefficients[world, row, h] = gaps[h]
                acceptance.coefficients[world, row, 4 + h] = c[h]
            changed = T.alloc_local((1,), "bool")
            pair_kind = kind[0]
            accept_pair(
                DatPair(pair_kind, c, gaps, owners),
                F[I[Field.dat_gamma]],
                acceptance,
                world,
                changed,
                I,
            )
            if changed[0]:
                active_row = T.atomic_add(acceptance.count[world], 1, return_prev=True)
                acceptance.active[world, active_row] = row
        else:
            T.atomic_or(state.count[2], 1)
