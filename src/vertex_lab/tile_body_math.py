# ruff: noqa: E741
"""World-left rigid Jacobians, rotations and six-dimensional block algebra."""

import tilelang.language.common as T
from .fields import Field


@T.macro
def quaternion_matrix(q, R):
    for i in T.unroll(3):
        j, k = (i + 1) % 3, (i + 2) % 3
        R[i, i] = 1 - 2 * (q[j + 1] * q[j + 1] + q[k + 1] * q[k + 1])
        R[i, j] = 2 * (q[i + 1] * q[j + 1] - q[0] * q[k + 1])
        R[i, k] = 2 * (q[i + 1] * q[k + 1] + q[0] * q[j + 1])


@T.macro
def quaternion_multiply(a, b, q):
    q[0] = a[0] * b[0]
    for i in T.unroll(3):
        q[0] -= a[i + 1] * b[i + 1]
        q[i + 1] = (
            a[0] * b[i + 1]
            + b[0] * a[i + 1]
            + a[(i + 1) % 3 + 1] * b[(i + 2) % 3 + 1]
            - a[(i + 2) % 3 + 1] * b[(i + 1) % 3 + 1]
        )


@T.macro
def rotation_increment(theta, q):
    square = T.alloc_var("float32", init=0)
    for i in T.unroll(3):
        square += theta[i] * theta[i]
    angle = T.sqrt(square)
    scale = T.if_then_else(
        square < 1e-8, 0.5 - square / 48, T.sin(0.5 * angle) / T.max(angle, 1e-20)
    )
    q[0] = T.cos(0.5 * angle)
    for i in T.unroll(3):
        q[i + 1] = theta[i] * scale


@T.macro
def quaternion_log(q, theta):
    square = T.alloc_var("float32", init=0)
    for i in T.unroll(3):
        square += q[i + 1] * q[i + 1]
    sn = T.sqrt(square)
    sign = T.if_then_else(q[0] < 0, -1.0, 1.0)
    angle = 2 * T.atan2(sn, T.abs(q[0]))
    scale = T.if_then_else(square < 1e-12, 2.0, angle / T.max(sn, 1e-20)) * sign
    for i in T.unroll(3):
        theta[i] = scale * q[i + 1]


@T.macro
def point_jacobian(lever, J):
    for i in T.unroll(3):
        for j in T.unroll(6):
            J[i, j] = T.float32(i == j)
        J[i, 3 + (i + 1) % 3] = lever[(i + 2) % 3]
        J[i, 3 + (i + 2) % 3] = -lever[(i + 1) % 3]


@T.macro
def point_direction(vertex, I, layout, Q, Pose, P, world, soft_n, bodies, out):
    if bodies > 0:
        owner = I[layout[Field.vertex_body] + vertex]
        if owner >= 0:
            for i in T.unroll(3):
                j, k = (i + 1) % 3, (i + 2) % 3
                out[i] = (
                    P[soft_n + 2 * owner, i, world]
                    + P[soft_n + 2 * owner + 1, j, world]
                    * (Q[vertex, k] - Pose[world, owner, k])
                    - P[soft_n + 2 * owner + 1, k, world]
                    * (Q[vertex, j] - Pose[world, owner, j])
                )
        else:
            for i in T.unroll(3):
                out[i] = P[vertex, i, world]
    else:
        for i in T.unroll(3):
            out[i] = P[vertex, i, world]


@T.macro
def inverse6(H, inv, valid):
    L = T.alloc_local((6, 6), "float32")
    V = T.alloc_local((6, 6), "float32")
    valid[0] = 1
    for i in T.unroll(6):
        for j in T.unroll(6):
            L[i, j], V[i, j] = 0.0, 0.0
    for i in T.unroll(6):
        for j in T.unroll(i + 1):
            a = T.alloc_var("float32", init=H[i, j])
            for k in T.unroll(j):
                a -= L[i, k] * L[j, k]
            if i == j:
                if a <= 0 or not T.call_extern("bool", "isfinite", a):
                    valid[0] = 0
                L[i, j] = T.sqrt(T.max(a, 1e-30))
            else:
                L[i, j] = a / L[j, j]
    for col in T.unroll(6):
        for i in T.unroll(6):
            a = T.alloc_var("float32", init=T.float32(i == col))
            for j in T.unroll(i):
                a -= L[i, j] * V[j, col]
            V[i, col] = a / L[i, i]
    for i in T.unroll(6):
        for j in T.unroll(6):
            inv[i, j] = 0
            for k in T.unroll(6):
                inv[i, j] += V[k, i] * V[k, j]


@T.macro
def pair_ownership(I, ids, result):
    result[0], result[1] = 0, 1
    if I[Field.collision_vertex_mask] != 0:
        for h in T.unroll(4):
            if I[I[Field.collision_vertex_mask] + ids[h]] == 0:
                result[0] = 1
    if I[Field.body_count] > 0:
        owner = I[I[Field.vertex_body] + ids[0]]
        same = T.alloc_var("bool", init=owner >= 0)
        for h in T.unroll(4):
            other = I[I[Field.vertex_body] + ids[h]]
            if other != owner:
                same = False
            if other >= 0:
                result[1] = 0
        result[0] = T.max(result[0], T.int32(same))
        if I[Field.body_collision_filter] > 0:
            other = I[I[Field.vertex_body] + ids[3]]
            if owner >= 0 and other >= 0:
                if (
                    I[
                        I[Field.body_collision_filter]
                        + owner * I[Field.body_count]
                        + other
                    ]
                    != 0
                ):
                    result[0] = 1


@T.macro
def block_precondition(Inv, BodyInv, v, w, soft_n, bodies, r, z):
    if bodies > 0 and v >= soft_n:
        for i in T.unroll(6):
            z[i] = 0
            for j in T.unroll(6):
                z[i] += BodyInv[(v - soft_n) // 2, i, j, w] * r[j]
    else:
        for i in T.unroll(3):
            z[i] = 0
            for j in T.unroll(3):
                # Upper triangle row-major packing, identical to sym_index.
                a, b = T.min(i, j), T.max(i, j)
                z[i] += Inv[v, a * 3 - a * (a + 1) // 2 + b, w] * r[j]
