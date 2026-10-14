# ruff: noqa: E741
"""Primitive algebra called inside the ordinary candidate/slot kernels."""

import tilelang.language.common as T
from vertex_lab.common.fields import Field
from vertex_lab.common.fields import ShapeField as S
from vertex_lab.contact.tile_shape_bounds import vertex_shape
from vertex_lab.contact.tile_shape import pair_distance
from vertex_lab.model.tile_body_math import quaternion_matrix
from vertex_lab.contact.tile_geometry import triangle_contact_geometry
from vertex_lab.contact.tile_contact_identity import geometry_support
from vertex_lab.contact.tile_shape import rigid_support
from vertex_lab.contact.tile_shape import shape_direction, round_down
from vertex_lab.contact.retained_dat.tile_relative_accept import unknown, accept_pair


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
def primitive_distance(
    I,
    F,
    Q,
    BodyPose,
    w,
    a,
    b,
    weights,
    normal,
    distance,
    points,
    status,
    feature=None,
    key=None,
    ids=None,
):
    meta = I[Field.shape_geometry]
    Shapes = T.make_tensor(
        I.access_ptr("rw", offset=I[meta + S.shapes]), (I[meta + S.count], 4), "int32"
    )
    Data = T.make_tensor(
        F.access_ptr("rw", offset=I[meta + S.data]), (I[meta + S.count], 15), "float32"
    )
    Triangles = T.make_tensor(
        I.access_ptr("rw", offset=I[Field.surface_tri_indices]),
        (I[meta + S.triangles], 3),
        "int32",
    )
    Pose = T.make_tensor(
        BodyPose.access_ptr("rw", offset=w * BodyPose.shape[1] * 7),
        (1, BodyPose.shape[1], 7),
        "float32",
    )
    Positions = T.make_tensor(Q.access_ptr("rw"), (1, Q.shape[0], 3), "float32")
    result = T.alloc_local((1, 1, 7), "float32")
    flags = T.alloc_local((1, 1, 2), "int32")
    normals = T.alloc_local((1, 1, 3), "float32")
    if key is not None and feature is None:
        geometry_support(I, 2, a, b, key)
    pair_distance(
        Shapes,
        Data,
        Triangles,
        Positions,
        Pose,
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
            target = T.alloc_local((3,), "float32")
            aa = T.alloc_local((3,), "float32")
            bb = T.alloc_local((3,), "float32")
            cc = T.alloc_local((3,), "float32")
            closest = T.alloc_local((3,), "float32")
            bary = T.alloc_local((3,), "float32")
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
            triangle_contact_geometry(aa, bb, cc, target, closest, bary)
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
    I,
    F,
    Q,
    BodyPose,
    BodyMotion,
    D,
    Curve,
    a,
    b,
    normal,
    ids,
    owners,
    c,
    gaps,
    valid,
    kind,
    w,
):
    meta = I[Field.shape_geometry]
    Shapes = T.make_tensor(
        I.access_ptr("rw", offset=I[meta + S.shapes]), (I[meta + S.count], 4), "int32"
    )
    Data = T.make_tensor(
        F.access_ptr("rw", offset=I[meta + S.data]), (I[meta + S.count], 15), "float32"
    )
    Vertices = T.make_tensor(
        F.access_ptr("rw", offset=I[meta + S.points]),
        (I[meta + S.vertices], 3),
        "float32",
    )
    Pose = T.make_tensor(
        BodyPose.access_ptr("rw", offset=w * BodyPose.shape[1] * 7),
        (1, BodyPose.shape[1], 7),
        "float32",
    )
    Motion = T.make_tensor(
        BodyMotion.access_ptr("rw", offset=w * BodyMotion.shape[1] * 6),
        (1, BodyMotion.shape[1], 6),
        "float32",
    )
    Radii = T.make_tensor(
        F.access_ptr("rw", offset=I[meta + S.radii]), (I[meta + S.count],), "float32"
    )
    origin = T.alloc_local((3,), "float32")
    neg = T.alloc_local((3,), "float32")
    pa = T.alloc_local((3,), "float32")
    pb = T.alloc_local((3,), "float32")
    coefficient = T.alloc_local((1,), "float32")
    for k in T.unroll(3):
        origin[k] = Pose[0, Shapes[a, 1], k]
        neg[k] = -normal[k]
    rigid_support(Shapes, Data, Vertices, Pose, 0, a, neg, origin, pa)
    shape_direction(
        Shapes, Data, Vertices, Pose, Motion, Radii, 0, a, normal, coefficient
    )
    ids[0] = I[I[meta + S.proxies] + a]
    c[0] = coefficient[0]
    kind[0] = 0
    if b >= 0:
        kind[0] = 1
        ids[1], c[1] = ids[0], c[0]
        ids[2] = I[I[meta + S.proxies] + b]
        ids[3] = ids[2]
        shape_direction(
            Shapes, Data, Vertices, Pose, Motion, Radii, 0, b, neg, coefficient
        )
        c[2], c[3] = coefficient[0], coefficient[0]
        rigid_support(Shapes, Data, Vertices, Pose, 0, b, normal, origin, pb)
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
def emit_primitive_dat(
    state,
    left,
    right,
    world,
    D,
    Curve,
    Coefficients,
    Previous,
    Next,
    Active,
    ActiveCount,
):
    I, F, Q = state.integers, state.scalars, state.positions
    pair = T.alloc_local((2,), "int32")
    primitive_pair(I, left, right, pair)
    weights = T.alloc_local((4,), "float32")
    normal = T.alloc_local((3,), "float32")
    distance = T.alloc_local((1,), "float32")
    points = T.alloc_local((4, 3), "float32")
    status = T.alloc_local((1,), "int32")
    primitive_distance(
        I,
        F,
        Q,
        state.pose,
        world,
        pair[0],
        pair[1],
        weights,
        normal,
        distance,
        points,
        status,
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
            I,
            F,
            Q,
            state.pose,
            state.motion,
            D,
            Curve,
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
                Coefficients[world, row, h] = gaps[h]
                Coefficients[world, row, 4 + h] = c[h]
            changed = T.alloc_local((1,), "bool")
            accept_pair(
                kind[0],
                c,
                gaps,
                F[I[Field.dat_gamma]],
                owners,
                Previous,
                Next,
                world,
                changed,
            )
            if changed[0]:
                active_row = T.atomic_add(ActiveCount[world], 1, return_prev=True)
                Active[world, active_row] = row
        else:
            T.atomic_or(state.count[2], 1)
