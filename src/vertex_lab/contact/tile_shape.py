"""Analytic support and fixed-feature primitive distance, without GJK.

Negative IDs encode a triangle as -1-triangle_id or a standalone point as
-1-triangle_count-vertex_id. Unsupported distance pairs report invalid geometry.
"""

import tilelang.language as T
from vertex_lab.model.tile_body_math import quaternion_matrix
from vertex_lab.contact.tile_geometry import triangle_contact_geometry
from vertex_lab.contact.tile_contact_identity import reduce_key, feature_ids
from vertex_lab.contact.retained_dat.tile_contact import edge_st


@T.macro
def dot3(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


@T.macro
def cross3(a, b, result):
    result[0] = a[1] * b[2] - a[2] * b[1]
    result[1] = a[2] * b[0] - a[0] * b[2]
    result[2] = a[0] * b[1] - a[1] * b[0]


@T.macro
def rigid_support(
    Shapes, Data, Vertices, Pose, w, shape, d, origin, out, centered=False
):
    body = Shapes[shape, 1]
    kind = Shapes[shape, 0]
    quat = T.alloc_local((4,), "float32")
    rotation = T.alloc_local((3, 3), "float32")
    body_d = T.alloc_local((3,), "float32")
    local_d = T.alloc_local((3,), "float32")
    point = T.alloc_local((3,), "float32")
    local = T.alloc_local((3,), "float32")
    for k in T.unroll(4):
        quat[k] = Pose[w, body, 3 + k]
    quaternion_matrix(quat, rotation)
    for k in T.unroll(3):
        body_d[k] = 0
        for j in T.unroll(3):
            body_d[k] += rotation[j, k] * d[j]
    for k in T.unroll(3):
        local_d[k] = 0
        for j in T.unroll(3):
            local_d[k] += Data[shape, 3 + 3 * j + k] * body_d[j]
    if kind == 4:
        best = T.alloc_var("float32", init=-3.402823466e38)
        ties = T.alloc_var("int32", init=0)
        for j in T.serial(Shapes[shape, 3]):
            vertex = Shapes[shape, 2] + j
            value = T.alloc_var("float32", init=0)
            for k in T.unroll(3):
                value += Vertices[vertex, k] * local_d[k]
            if value > best:
                best = value
                ties = 1
                for k in T.unroll(3):
                    point[k] = Vertices[vertex, k]
            elif centered and value == best:
                ties += 1
                for k in T.unroll(3):
                    point[k] += Vertices[vertex, k]
        if centered:
            for k in T.unroll(3):
                point[k] /= T.float32(ties)
    elif kind == 1:
        for k in T.unroll(3):
            point[k] = T.if_then_else(
                local_d[k] >= 0, Data[shape, 12 + k], -Data[shape, 12 + k]
            )
            if centered and local_d[k] == 0:
                point[k] = 0
    elif kind == 3:
        length = T.sqrt(local_d[0] * local_d[0] + local_d[1] * local_d[1])
        for k in T.unroll(2):
            point[k] = T.if_then_else(
                length > 0, Data[shape, 12] * local_d[k] / T.max(length, 1e-30), 0
            )
        point[2] = T.if_then_else(local_d[2] >= 0, Data[shape, 13], -Data[shape, 13])
    else:
        spherical_length = T.sqrt(dot3(local_d, local_d))
        for k in T.unroll(3):
            point[k] = T.if_then_else(
                spherical_length > 0,
                Data[shape, 12] * local_d[k] / T.max(spherical_length, 1e-30),
                T.if_then_else(k == 0, Data[shape, 12], 0),
            )
        if kind == 2:
            point[2] += T.if_then_else(
                local_d[2] >= 0, Data[shape, 13], -Data[shape, 13]
            )
    for k in T.unroll(3):
        local[k] = Data[shape, k]
        for j in T.unroll(3):
            local[k] += Data[shape, 3 + 3 * k + j] * point[j]
    for k in T.unroll(3):
        out[k] = Pose[w, body, k] - origin[k]
        for j in T.unroll(3):
            out[k] += rotation[k, j] * local[j]


@T.macro
def shape_axis(Shapes, Data, Pose, w, shape, origin, center, axis):
    body = Shapes[shape, 1]
    q = T.alloc_local((4,), "float32")
    R = T.alloc_local((3, 3), "float32")
    for k in T.unroll(4):
        q[k] = Pose[w, body, 3 + k]
    quaternion_matrix(q, R)
    for k in T.unroll(3):
        center[k] = Pose[w, body, k] - origin[k]
        axis[k] = 0
        for j in T.unroll(3):
            center[k] += R[k, j] * Data[shape, j]
            axis[k] += R[k, j] * Data[shape, 5 + 3 * j]


@T.macro
def segment_witness(p0, p1, q0, q1, left, right, centered=False):
    st = T.alloc_local((2,), "float32")
    edge_st(p0, p1, q0, q1, st, epsilon=0)
    if centered:
        aa = T.alloc_var("float64", init=0)
        ab = T.alloc_var("float64", init=0)
        bb = T.alloc_var("float64", init=0)
        ap = T.alloc_var("float64", init=0)
        bp = T.alloc_var("float64", init=0)
        for k in T.unroll(3):
            u = T.float64(p1[k]) - T.float64(p0[k])
            v = T.float64(q1[k]) - T.float64(q0[k])
            delta = T.float64(q0[k]) - T.float64(p0[k])
            aa += u * u
            ab += u * v
            bb += v * v
            ap += delta * u
            bp += delta * v
        if aa > 0 and bb > 0 and aa * bb - ab * ab <= 1e-14 * aa * bb:
            lo = T.max(0.0, T.min(ap / aa, (ap + ab) / aa))
            hi = T.min(1.0, T.max(ap / aa, (ap + ab) / aa))
            if lo <= hi:
                st[0] = T.float32((lo + hi) * 0.5)
                st[1] = T.float32(
                    T.min(1.0, T.max(0.0, (T.float64(st[0]) * ab - bp) / bb))
                )
    for k in T.unroll(3):
        left[k] = p0[k] + st[0] * (p1[k] - p0[k])
        right[k] = q0[k] + st[1] * (q1[k] - q0[k])


@T.macro
def segment_triangle(p0, p1, a, b, c, left, right):
    best = T.alloc_var("float32", init=3.402823466e38)
    x = T.alloc_local((3,), "float32")
    y = T.alloc_local((3,), "float32")
    bary = T.alloc_local((3,), "float32")
    for endpoint in T.unroll(2):
        for k in T.unroll(3):
            x[k] = p0[k] if endpoint == 0 else p1[k]
        triangle_contact_geometry(a, b, c, x, y, bary)
        square = T.alloc_var("float32", init=0)
        for k in T.unroll(3):
            square += (x[k] - y[k]) * (x[k] - y[k])
        if square < best:
            best = square
            for k in T.unroll(3):
                left[k], right[k] = x[k], y[k]
    edge0 = T.alloc_local((3,), "float32")
    edge1 = T.alloc_local((3,), "float32")
    for edge in T.unroll(3):
        for k in T.unroll(3):
            edge0[k] = a[k] if edge == 0 else b[k] if edge == 1 else c[k]
            edge1[k] = b[k] if edge == 0 else c[k] if edge == 1 else a[k]
        segment_witness(p0, p1, edge0, edge1, x, y)
        square = T.alloc_var("float32", init=0)
        for k in T.unroll(3):
            square += (x[k] - y[k]) * (x[k] - y[k])
        if square < best:
            best = square
            for k in T.unroll(3):
                left[k], right[k] = x[k], y[k]
    # The remaining closest feature is a segment crossing the face interior.
    u = T.alloc_local((3,), "float32")
    v = T.alloc_local((3,), "float32")
    d = T.alloc_local((3,), "float32")
    r = T.alloc_local((3,), "float32")
    cross = T.alloc_local((3,), "float32")
    for k in T.unroll(3):
        u[k], v[k], d[k], r[k] = b[k] - a[k], c[k] - a[k], p1[k] - p0[k], p0[k] - a[k]
    cross3(d, v, cross)
    det = dot3(u, cross)
    if det != 0:
        s = dot3(r, cross) / det
        cross3(r, u, cross)
        t = dot3(d, cross) / det
        along = dot3(v, cross) / det
        if s >= 0 and t >= 0 and s + t <= 1 and along >= 0 and along <= 1:
            for k in T.unroll(3):
                left[k] = p0[k] + along * d[k]
                right[k] = left[k]


@T.macro
def pair_distance(
    Shapes,
    Data,
    Triangles,
    Q,
    Pose,
    Result,
    Status,
    w,
    row,
    a_id,
    b_id,
    tolerance,
    Normals=None,
    feature=None,
    canonical=None,
):
    valid = T.alloc_var("bool", init=False)
    if a_id >= 0:
        if Shapes[a_id, 0] == 0 or Shapes[a_id, 0] == 2:
            if b_id < 0:
                valid = True
            else:
                valid = Shapes[b_id, 0] == 0 or Shapes[b_id, 0] == 2
        elif Shapes[a_id, 0] == 3 and b_id < 0:
            valid = (-1 - b_id >= Triangles.shape[0]) if feature is None else (feature[2] < 0)
    Status[w, row, 0], Status[w, row, 1] = 3, 0
    for k in T.unroll(7):
        Result[w, row, k] = 0
    if Normals is not None:
        for k in T.unroll(3):
            Normals[w, row, k] = 0
    if valid:
        origin = T.alloc_local((3,), "float32")
        p0 = T.alloc_local((3,), "float32")
        p1 = T.alloc_local((3,), "float32")
        center = T.alloc_local((3,), "float32")
        axis = T.alloc_local((3,), "float32")
        left = T.alloc_local((3,), "float32")
        right = T.alloc_local((3,), "float32")
        for k in T.unroll(3):
            origin[k] = Pose[w, Shapes[a_id, 1], k]
        shape_axis(Shapes, Data, Pose, w, a_id, origin, center, axis)
        half = T.if_then_else(Shapes[a_id, 0] == 2, Data[a_id, 13], 0)
        for k in T.unroll(3):
            p0[k] = center[k] - half * axis[k]
            p1[k] = center[k] + half * axis[k]
        rb = T.alloc_var("float32", init=0)
        if b_id < 0:
            triangle = -1 - b_id
            if (triangle >= Triangles.shape[0]) if feature is None else (feature[2] < 0):
                for k in T.unroll(3):
                    right[k] = Q[w, triangle - Triangles.shape[0] if feature is None else feature[1], k] - origin[k]
                if Shapes[a_id, 0] != 3:
                    segment_witness(p0, p1, right, right, left, right)
            elif feature is not None and feature[3] < 0:
                q0 = T.alloc_local((3,), "float32")
                q1 = T.alloc_local((3,), "float32")
                for k in T.unroll(3):
                    q0[k] = Q[w,feature[1],k] - origin[k]
                    q1[k] = Q[w,feature[2],k] - origin[k]
                segment_witness(p0,p1,q0,q1,left,right)
            else:
                a = T.alloc_local((3,), "float32")
                b = T.alloc_local((3,), "float32")
                c = T.alloc_local((3,), "float32")
                for k in T.unroll(3):
                    a[k] = Q[w, Triangles[triangle, 0] if feature is None else feature[1], k] - origin[k]
                    b[k] = Q[w, Triangles[triangle, 1] if feature is None else feature[2], k] - origin[k]
                    c[k] = Q[w, Triangles[triangle, 2] if feature is None else feature[3], k] - origin[k]
                if Shapes[a_id, 0] == 0:
                    bary = T.alloc_local((3,), "float32")
                    triangle_contact_geometry(a, b, c, center, right, bary)
                    for k in T.unroll(3):
                        left[k] = center[k]
                else:
                    segment_triangle(p0, p1, a, b, c, left, right)
        else:
            shape_axis(Shapes, Data, Pose, w, b_id, origin, center, axis)
            half_b = T.if_then_else(Shapes[b_id, 0] == 2, Data[b_id, 13], 0)
            q0 = T.alloc_local((3,), "float32")
            q1 = T.alloc_local((3,), "float32")
            for k in T.unroll(3):
                q0[k] = center[k] - half_b * axis[k]
                q1[k] = center[k] + half_b * axis[k]
            segment_witness(p0, p1, q0, q1, left, right, centered=True)
            rb = Data[b_id, 12]
        if canonical is not None:
            ci, key, contact_ids, contact_weights = canonical
            for h in T.unroll(4):
                contact_weights[h] = 0
            contact_weights[0],contact_weights[1] = 1,-1
            if b_id < 0:
                # Classify with the existing world-space witness, before the
                # single final gap/normal and body-local witness construction.
                if contact_ids[3] >= 0:
                    aa = T.alloc_local((3,),"float32")
                    bb = T.alloc_local((3,),"float32")
                    cc = T.alloc_local((3,),"float32")
                    target = T.alloc_local((3,),"float32")
                    closest = T.alloc_local((3,),"float32")
                    bary = T.alloc_local((3,),"float32")
                    for k in T.unroll(3):
                        mesh_origin = Q[w,contact_ids[1],k]
                        aa[k] = 0
                        bb[k] = Q[w,contact_ids[2],k]-mesh_origin
                        cc[k] = Q[w,contact_ids[3],k]-mesh_origin
                        world_witness = T.alloc_var("float32",init=origin[k]+right[k])
                        target[k] = world_witness-mesh_origin
                    triangle_contact_geometry(aa,bb,cc,target,closest,bary)
                    for h in T.unroll(3):
                        contact_weights[1+h] = -bary[h]
                elif contact_ids[2] >= 0:
                    numerator = T.alloc_var("float32",init=0)
                    denominator = T.alloc_var("float32",init=0)
                    for k in T.unroll(3):
                        direction = Q[w,contact_ids[2],k]-Q[w,contact_ids[1],k]
                        world_witness = T.alloc_var("float32",init=origin[k]+right[k])
                        numerator += (world_witness-Q[w,contact_ids[1],k])*direction
                        denominator += direction*direction
                    t = T.min(1.0,T.max(0.0,numerator/T.max(denominator,1e-30)))
                    contact_weights[1],contact_weights[2] = -(1-t),-t
                reduce_key(ci,key,contact_ids,contact_weights)
                feature_ids(ci,key[0],key[1],contact_ids,analytic=True)
                if contact_ids[3] < 0 and Shapes[a_id,0] != 3:
                    q0 = T.alloc_local((3,),"float32")
                    q1 = T.alloc_local((3,),"float32")
                    for k in T.unroll(3):
                        q0[k] = Q[w,contact_ids[1],k]-origin[k]
                        q1[k] = Q[w,T.if_then_else(contact_ids[2]>=0,contact_ids[2],contact_ids[1]),k]-origin[k]
                    segment_witness(p0,p1,q0,q1,left,right)
        gap = T.alloc_var("float32", init=0)
        if Shapes[a_id, 0] == 3:
            z = T.alloc_var("float32", init=0)
            radial = T.alloc_local((3,), "float32")
            for k in T.unroll(3):
                z += (right[k] - center[k]) * axis[k]
            for k in T.unroll(3):
                radial[k] = right[k] - center[k] - z * axis[k]
            length = T.sqrt(dot3(radial, radial))
            dr, dz = length - Data[a_id, 12], T.abs(z) - Data[a_id, 13]
            gap = T.sqrt(
                T.max(dr, 0) * T.max(dr, 0) + T.max(dz, 0) * T.max(dz, 0)
            ) + T.min(T.max(dr, dz), 0)
            rr = T.min(length, Data[a_id, 12])
            zz = T.min(Data[a_id, 13], T.max(-Data[a_id, 13], z))
            for k in T.unroll(3):
                left[k] = (
                    center[k] + zz * axis[k] + radial[k] * rr / T.max(length, 1e-30)
                )
                if Normals is not None:
                    component = (
                        -T.max(dr, 0) * radial[k] / T.max(length, 1e-30)
                        - T.max(dz, 0) * T.if_then_else(z >= 0, 1.0, -1.0) * axis[k]
                    )
                    Normals[w, row, k] = T.if_then_else(
                        gap > tolerance, component / T.max(gap, 1e-30), 0
                    )
        else:
            square = T.alloc_var("float32", init=0)
            for k in T.unroll(3):
                square += (left[k] - right[k]) * (left[k] - right[k])
            length = T.sqrt(square)
            gap = length - Data[a_id, 12] - rb
            for k in T.unroll(3):
                direction = (left[k] - right[k]) / T.max(length, 1e-30)
                if Normals is not None:
                    Normals[w, row, k] = T.if_then_else(gap > tolerance, direction, 0)
                left[k] -= Data[a_id, 12] * direction
                right[k] += rb * direction
        Result[w, row, 0] = T.max(gap, 0)
        Status[w, row, 0], Status[w, row, 1] = T.if_then_else(gap > tolerance, 1, 2), 1
        for k in T.unroll(3):
            Result[w, row, 1 + k], Result[w, row, 4 + k] = (
                origin[k] + left[k],
                origin[k] + right[k],
            )

        if canonical is not None and b_id < 0 and canonical[2][3] < 0:
            contact_ids,contact_weights = canonical[2],canonical[3]
            for h in T.unroll(4):
                contact_weights[h] = 0
            contact_weights[0],contact_weights[1] = 1,-1
            if contact_ids[2] >= 0:
                numerator = T.alloc_var("float32",init=0)
                denominator = T.alloc_var("float32",init=0)
                for k in T.unroll(3):
                    direction = Q[w,contact_ids[2],k]-Q[w,contact_ids[1],k]
                    numerator += (Result[w,row,4+k]-Q[w,contact_ids[1],k])*direction
                    denominator += direction*direction
                t = T.min(1.0,T.max(0.0,numerator/T.max(denominator,1e-30)))
                contact_weights[1],contact_weights[2] = -(1-t),-t


@T.macro
def round_down(value):
    result = T.alloc_var("float32", init=T.float32(value))
    if T.float64(result) > value:
        result = T.call_extern("float32", "nextafterf", result, -T.infinity("float32"))
    return result


@T.macro
def shape_direction(Shapes, Data, Vertices, Pose, Motion, Radii, w, shape, normal, out):
    body = Shapes[shape, 1]
    origin = T.alloc_local((3,), "float32")
    theta = T.alloc_local((3,), "float32")
    angular_direction = T.alloc_local((3,), "float32")
    query = T.alloc_local((3,), "float32")
    point = T.alloc_local((3,), "float32")
    for i in T.unroll(3):
        origin[i] = Pose[w, body, i]
        theta[i] = Motion[w, body, 3 + i]
    cross3(normal, theta, angular_direction)
    for i in T.unroll(3):
        query[i] = -angular_direction[i]
    rigid_support(Shapes, Data, Vertices, Pose, w, shape, query, origin, point)
    value = T.alloc_var("float64", init=0)
    theta2 = T.alloc_var("float64", init=0)
    normal2 = T.alloc_var("float64", init=0)
    for i in T.unroll(3):
        value += T.float64(normal[i]) * T.float64(Motion[w, body, i])
        value += T.float64(angular_direction[i]) * T.float64(point[i])
        theta2 += T.float64(theta[i]) * T.float64(theta[i])
        normal2 += T.float64(normal[i]) * T.float64(normal[i])
    value -= 0.5 * T.sqrt(normal2) * theta2 * T.float64(Radii[shape])
    # Support/rotation inputs are FP32. Reserve rounding margin independently of
    # the physical gap; the principal-motion curvature remains the same bound.
    value -= 64 * 2**-23 * T.sqrt(normal2 * theta2) * T.float64(Radii[shape])
    out[0] = round_down(value)
