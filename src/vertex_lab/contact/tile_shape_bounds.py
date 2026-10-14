# ruff: noqa: E741
"""Shape tags and conservative bounds used by the native geometry queries."""

import tilelang.language.common as T
from vertex_lab.model.tile_body_math import quaternion_matrix
from vertex_lab.common.fields import Field
from vertex_lab.common.fields import ShapeField as S
from vertex_lab.contact.tile_shape import rigid_support
from vertex_lab.contact.tile_shape import shape_direction, round_down


@T.macro
def vertex_shape(I, vertex):
    shape = T.alloc_var("int32", init=-1)
    if I[Field.vertex_shape] != 0:
        shape = I[I[Field.vertex_shape] + 2 * vertex] - 1
    return shape


@T.macro
def vertex_extent(I, vertex):
    radius = T.alloc_var("float32", init=0)
    if I[Field.vertex_shape] != 0:
        radius = T.reinterpret(I[I[Field.vertex_shape] + 2 * vertex + 1], "float32")
    return radius


@T.macro
def shape_pair_eligible(kind, left, right, I):
    valid = T.alloc_var("bool", init=True)
    if kind == 0 and I[Field.vertex_shape] != 0:
        a = vertex_shape(I, left)
        b = vertex_shape(I, I[I[Field.surface_tri_indices] + 3 * right])
        if b >= 0:
            # Shape/triangle is owned by the shape query. Vertex/shape is
            # retained only for isolated points without an incident triangle.
            valid = (a >= 0 and a < b) or a == -1
    return valid


@T.macro
def swept_shape_bounds(I, F, Pose, Motion, world, shape, bounds):
    # Support extrema plus whole-shape directional motion cover every fraction
    # of the existing rigid proposal, including rotation about a fixed origin.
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
    Radii = T.make_tensor(
        F.access_ptr("rw", offset=I[meta + S.radii]), (I[meta + S.count],), "float32"
    )
    origin = T.alloc_local((3,), "float32")
    normal = T.alloc_local((3,), "float32")
    query = T.alloc_local((3,), "float32")
    point = T.alloc_local((3,), "float32")
    motion = T.alloc_local((1,), "float32")
    body = Shapes[shape, 1]
    for k in T.unroll(3):
        origin[k] = Pose[world, body, k]
    for axis in T.unroll(3):
        for side in T.unroll(2):
            for k in T.unroll(3):
                normal[k] = T.float32(k == axis) * (1 - 2 * side)
                query[k] = -normal[k]
            rigid_support(
                Shapes, Data, Vertices, Pose, world, shape, query, origin, point
            )
            shape_direction(
                Shapes,
                Data,
                Vertices,
                Pose,
                Motion,
                Radii,
                world,
                shape,
                normal,
                motion,
            )
            pad = 64 * 2**-23 * T.max(1.0, T.abs(origin[axis]) + Radii[shape])
            value = T.float64(1 - 2 * side) * (
                T.float64(origin[axis]) + T.float64(point[axis])
            )
            value += T.min(T.float64(0), T.float64(motion[0])) - T.float64(pad)
            bounds[side, axis] = (1 - 2 * side) * round_down(value)


@T.macro
def search_bound(I, Delta, world, vertex, axis, side, start, end, curved, analytic):
    value = T.alloc_var("float32", init=0)
    if side == 0:
        value = T.min(start, end) - (Delta[world, vertex, 3] if curved else 0)
    else:
        value = T.max(start, end) + (Delta[world, vertex, 3] if curved else 0)
    if analytic and vertex_shape(I, vertex) >= 0:
        value = Delta[world, vertex, 4 + 3 * side + axis]
    return value


@T.macro
def transform_point(Pose, world, body, local, out):
    quat = T.alloc_local((4,), "float32")
    R = T.alloc_local((3, 3), "float32")
    for k in T.unroll(4):
        quat[k] = Pose[world, body, 3 + k]
    quaternion_matrix(quat, R)
    for k in T.unroll(3):
        out[k] = Pose[world, body, k]
        for j in T.unroll(3):
            out[k] += R[k, j] * local[j]


@T.macro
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
        quat = T.alloc_local((4,), "float32")
        R = T.alloc_local((3, 3), "float32")
        d = T.alloc_local((3,), "float32")
        local_d = T.alloc_local((3,), "float32")
        p = T.alloc_local((3,), "float32")
        for k in T.unroll(4):
            quat[k] = Pose[world, body, 3 + k]
        quaternion_matrix(quat, R)
        for k in T.unroll(3):
            d[k] = 0
            for j in T.unroll(3):
                d[k] -= R[j, k] * normal[j]
        if kind == 1 or kind == 4:
            start = I[I[meta + S.ranges] + 2 * shape]
            face_count = I[I[meta + S.ranges] + 2 * shape + 1]
            face = T.alloc_var("int32", init=start)
            best = T.alloc_var("float32", init=-T.infinity("float32"))
            for f in T.serial(face_count):
                score = T.alloc_var("float32", init=0)
                for k in T.unroll(3):
                    score += F[I[meta + S.normals] + 3 * (start + f) + k] * d[k]
                if score > best:
                    best, face = score, start + f
            first = I[I[meta + S.faces] + 2 * face]
            count = I[I[meta + S.faces] + 2 * face + 1]
            if sample < T.min(count, 4):
                corner = first + sample * count // T.min(count, 4)
                v = I[I[meta + S.corners] + corner]
                available[0] = 1
                for k in T.unroll(3):
                    point[k] = F[I[meta + S.polygon_points] + 3 * v + k]
        else:
            for k in T.unroll(3):
                local_d[k] = 0
                for j in T.unroll(3):
                    local_d[k] += F[data + 3 + 3 * j + k] * d[j]
            radial = T.sqrt(local_d[0] * local_d[0] + local_d[1] * local_d[1])
            length = T.sqrt(radial * radial + local_d[2] * local_d[2])
            for k in T.unroll(3):
                p[k] = F[data + 12] * local_d[k] / T.max(length, 1e-30)
            available[0] = T.if_then_else(sample == 0, 1, 0)
            if kind == 2:
                p[2] += T.if_then_else(local_d[2] >= 0, F[data + 13], -F[data + 13])
                if local_d[2] == 0:
                    p[2] = T.if_then_else(sample == 0, F[data + 13], -F[data + 13])
                    available[0] = 1
            elif kind == 3:
                for k in T.unroll(2):
                    p[k] = F[data + 12] * local_d[k] / T.max(radial, 1e-30)
                p[2] = T.if_then_else(local_d[2] >= 0, F[data + 13], -F[data + 13])
                if radial == 0:
                    p[0] = T.if_then_else(
                        sample == 0,
                        F[data + 12],
                        T.if_then_else(sample == 2, -F[data + 12], 0),
                    )
                    p[1] = T.if_then_else(
                        sample == 1,
                        F[data + 12],
                        T.if_then_else(sample == 3, -F[data + 12], 0),
                    )
                    available[0] = 1
                elif local_d[2] == 0 and sample < 2:
                    p[2] = T.if_then_else(sample == 0, F[data + 13], -F[data + 13])
                    available[0] = 1
            for k in T.unroll(3):
                point[k] = F[data + k]
                for j in T.unroll(3):
                    point[k] += F[data + 3 + 3 * k + j] * p[j]


@T.macro
def plane_positions(I, F, Q, Pose, Prior, State, w, plane, vertex, point, previous):
    for k in T.unroll(3):
        point[k] = Q[vertex, k]
        previous[k] = F[I[Field.old_q] + 3 * vertex + k]
    if State[plane, vertex, 7, w] > 0:
        local = T.alloc_local((3,), "float32")
        body = I[I[Field.vertex_body] + vertex]
        for k in T.unroll(3):
            local[k] = State[plane, vertex, 4 + k, w]
        transform_point(Pose, w, body, local, point)
        transform_point(Prior, w, body, local, previous)


@T.macro
def local_pair_radius(
    kind, left, right, I, Motion, world, margin, Radius, analytic=False
):
    a = T.alloc_var("float32", init=0.0)
    b = T.alloc_var("float32", init=0.0)
    if kind == 0:
        a = Motion[world, left] + (vertex_extent(I, left) if analytic else 0)
        for h in T.unroll(3):
            v = I[I[Field.surface_tri_indices] + 3 * right + h]
            b = T.max(b, Motion[world, v] + (vertex_extent(I, v) if analytic else 0))
    else:
        for h in T.unroll(2):
            va = I[I[Field.surface_edge_indices] + 4 * left + 2 + h]
            vb = I[I[Field.surface_edge_indices] + 4 * right + 2 + h]
            a = T.max(a, Motion[world, va])
            b = T.max(b, Motion[world, vb])
    Radius[0] = margin + a + b
