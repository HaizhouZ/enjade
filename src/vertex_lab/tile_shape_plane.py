"""Surface points for the existing plane-contact geometry and DAT."""

# ruff: noqa: E741
import tilelang.language.common as T
from .fields import Field
from .shape_fields import ShapeField as S
from .tile_body_math import quaternion_matrix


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
