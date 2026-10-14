"""Exact body-local contact points shared by response and matrix consumers.

The first sixteen slot channels keep their existing meaning. Optional channels
16:20 contain body+1 markers (zero means the original Q corner), and 20:32
contain COM-local points. Routing vertex IDs never replace a marked contact point.
"""

# ruff: noqa: E741
import tilelang.language.common as T
from .tile_body_math import quaternion_matrix, point_direction


@T.macro
def corner_position(Data, Pose, Q, world, slot, corner, vertex, out):
    body = T.alloc_var("int32", init=-1)
    if Data.shape[1] > 16:
        body = T.int32(Data[world, 16 + corner, slot]) - 1
    if body >= 0:
        q = T.alloc_local((4,), "float32")
        R = T.alloc_local((3, 3), "float32")
        for i in T.unroll(4):
            q[i] = Pose[world, body, 3 + i]
        quaternion_matrix(q, R)
        for i in T.unroll(3):
            out[i] = Pose[world, body, i]
            for j in T.unroll(3):
                out[i] += R[i, j] * Data[world, 20 + 3 * corner + j, slot]
    else:
        for i in T.unroll(3):
            out[i] = Q[vertex, i]


@T.macro
def relative_position(Data, Pose, Q, Ids, Weights, world, slot, out):
    for i in T.unroll(3):
        out[i] = 0
    for corner in T.unroll(4):
        vertex = Ids[world, corner, slot]
        if vertex >= 0:
            p = T.alloc_local((3,), "float32")
            corner_position(Data, Pose, Q, world, slot, corner, vertex, p)
            for i in T.unroll(3):
                out[i] += Weights[world, corner, slot] * p[i]


@T.macro
def corner_direction(
    Data, Pose, Q, I, layout, P, world, slot, corner, vertex, soft_n, bodies, out
):
    body = T.alloc_var("int32", init=-1)
    if Data.shape[1] > 16:
        body = T.int32(Data[world, 16 + corner, slot]) - 1
    if body >= 0:
        p = T.alloc_local((3,), "float32")
        corner_position(Data, Pose, Q, world, slot, corner, vertex, p)
        for i in T.unroll(3):
            j, k = (i + 1) % 3, (i + 2) % 3
            out[i] = (
                P[soft_n + 2 * body, i, world]
                + P[soft_n + 2 * body + 1, j, world] * (p[k] - Pose[world, body, k])
                - P[soft_n + 2 * body + 1, k, world] * (p[j] - Pose[world, body, j])
            )
    else:
        point_direction(vertex, I, layout, Q, Pose, P, world, soft_n, bodies, out)
