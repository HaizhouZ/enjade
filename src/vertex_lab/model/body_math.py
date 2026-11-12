# ruff: noqa: E741
"""Accurate rigid-pair separating normals; simulation state stays FP32."""

import tilelang.language.common as T

from vertex_lab.common.fields import Field
from vertex_lab.common.math import cofactor
from vertex_lab.common.views import local_arrays


@T.macro
def quaternion_matrix(q, R):
    for i in T.unroll(3):
        j, k = (i + 1) % 3, (i + 2) % 3
        R[i, i] = 1 - 2 * (q[j + 1] * q[j + 1] + q[k + 1] * q[k + 1])
        R[i, j] = 2 * (q[i + 1] * q[j + 1] - q[0] * q[k + 1])
        R[i, k] = 2 * (q[i + 1] * q[k + 1] + q[0] * q[j + 1])


@T.macro
def pose_matrix(Pose, world, body, matrix):
    if Pose.shape[2] == 12:
        for i in T.unroll(3):
            for j in T.unroll(3):
                matrix[i, j] = Pose[world, body, 3 + 3 * j + i]
    else:
        q = T.alloc_local((4,), "float32")
        for i in T.unroll(4):
            q[i] = Pose[world, body, 3 + i]
        quaternion_matrix(q, matrix)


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
def inverse6(H, inv, valid):
    L, V = local_arrays(2, (6, 6))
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
                if a <= 0 or not T.isfinite(a):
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
def corner_position(Data, Pose, Q, world, slot, corner, vertex, out):
    body = T.alloc_var("int32", init=-1)
    if Data.shape[1] > 16:
        body = T.int32(Data[world, 16 + corner, slot]) - 1
    if body >= 0:
        R = T.alloc_local((3, 3), "float32")
        pose_matrix(Pose, world, body, R)
        for i in T.unroll(3):
            out[i] = Pose[world, body, i]
            for j in T.unroll(3):
                out[i] += R[i, j] * Data[world, 20 + 3 * corner + j, slot]
    else:
        for i in T.unroll(3):
            out[i] = Q[vertex, i]


@T.macro
def relative_position(Data, Pose, Q, Ids, Weights, world, slot, out):
    p = T.alloc_local((3,), "float32")
    for i in T.unroll(3):
        out[i] = 0
    for corner in T.unroll(4):
        vertex = Ids[world, corner, slot]
        if vertex >= 0:
            corner_position(Data, Pose, Q, world, slot, corner, vertex, p)
            for i in T.unroll(3):
                out[i] += Weights[world, corner, slot] * p[i]


@T.macro
def curve_fraction(c, kappa, budget, gamma, result):
    # Solve .5*kappa*a*a + c*a <= budget. The stable branch avoids
    # cancellation at small budgets; a negative initial budget is not feasible.
    result[0] = 1.0
    if budget < 0:
        result[0] = 0.0
    elif c + 0.5 * kappa > budget:
        root = T.alloc_var("float32", init=1.0)
        if kappa > 0:
            d = T.sqrt(c * c + 2 * kappa * budget)
            if c >= 0:
                root = 2 * budget / T.max(d + c, 1e-30)
            else:
                root = (d - c) / kappa
        elif c > 0:
            root = budget / c
        result[0] = T.max(0.0, T.min(1.0, T.min(gamma * root, root - 1e-3)))


@T.macro
def inverse_frame(A, inverse, valid):
    det = T.alloc_var("float32", init=0.0)
    for i in T.unroll(3):
        j, k = (i + 1) % 3, (i + 2) % 3
        det += A[0, i] * (A[1, j] * A[2, k] - A[1, k] * A[2, j])
    valid[0] = T.int32(det > 1e-12)
    denominator = T.if_then_else(valid[0] != 0, det, 1.0)
    for i in T.unroll(3):
        for j in T.unroll(3):
            inverse[i, j] = cofactor(A, j, i) / denominator
