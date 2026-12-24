# ruff: noqa: E741
"""Accurate rigid-pair separating normals; simulation state stays FP32."""

import cutlass
from cutlass import cute

from enjade.common.fields import Field
from enjade.common.math import cofactor
from enjade.common.views import local_arrays


@cute.jit
def quaternion_matrix(q, R):
    for i in cutlass.range_constexpr(3):
        j, k = (i + 1) % 3, (i + 2) % 3
        R[i, i] = 1 - 2 * (q[j + 1] * q[j + 1] + q[k + 1] * q[k + 1])
        R[i, j] = 2 * (q[i + 1] * q[j + 1] - q[0] * q[k + 1])
        R[i, k] = 2 * (q[i + 1] * q[k + 1] + q[0] * q[j + 1])


@cute.jit
def pose_matrix(Pose, world, body, matrix, affine=False):
    if affine or cute.size(Pose, mode=[2]) == 12:
        for i in cutlass.range_constexpr(3):
            for j in cutlass.range_constexpr(3):
                matrix[i, j] = Pose[world, body, 3 + 3 * j + i]
    else:
        q = cute.make_rmem_tensor(cute.make_layout((4,)), cutlass.Float32)
        for i in cutlass.range_constexpr(4):
            q[i] = Pose[world, body, 3 + i]
        quaternion_matrix(q, matrix)


@cute.jit
def quaternion_multiply(a, b, q):
    q[0] = a[0] * b[0]
    for i in cutlass.range_constexpr(3):
        q[0] -= a[i + 1] * b[i + 1]
        q[i + 1] = (
            a[0] * b[i + 1]
            + b[0] * a[i + 1]
            + a[(i + 1) % 3 + 1] * b[(i + 2) % 3 + 1]
            - a[(i + 2) % 3 + 1] * b[(i + 1) % 3 + 1]
        )


@cute.jit
def rotation_increment(theta, q):
    square = cutlass.Float32(0)
    for i in cutlass.range_constexpr(3):
        square += theta[i] * theta[i]
    angle = cute.math.sqrt(square)
    scale = 0.5 - square / 48 if square < 1e-8 else cute.math.sin(0.5 * angle) / max(angle, 1e-20)
    q[0] = cute.math.cos(0.5 * angle)
    for i in cutlass.range_constexpr(3):
        q[i + 1] = theta[i] * scale


@cute.jit
def quaternion_log(q, theta):
    square = cutlass.Float32(0)
    for i in cutlass.range_constexpr(3):
        square += q[i + 1] * q[i + 1]
    sn = cute.math.sqrt(square)
    sign = (-1.0 if q[0] < 0 else 1.0)
    angle = 2 * cute.math.atan2(sn, abs(q[0]))
    scale = (2.0 if square < 1e-12 else angle / max(sn, 1e-20)) * sign
    for i in cutlass.range_constexpr(3):
        theta[i] = scale * q[i + 1]


@cute.jit
def point_jacobian(lever, J):
    for i in cutlass.range_constexpr(3):
        for j in cutlass.range_constexpr(6):
            J[i, j] = cutlass.Float32(i == j)
        J[i, 3 + (i + 1) % 3] = lever[(i + 2) % 3]
        J[i, 3 + (i + 2) % 3] = -lever[(i + 1) % 3]


@cute.jit
def inverse6(H, inv, valid):
    L, V = local_arrays(2, (6, 6))
    valid[0] = 1
    for i in cutlass.range_constexpr(6):
        for j in cutlass.range_constexpr(6):
            L[i, j], V[i, j] = 0.0, 0.0
    for i in cutlass.range_constexpr(6):
        for j in cutlass.range_constexpr(i + 1):
            a = cutlass.Float32(H[i, j])
            for k in cutlass.range_constexpr(j):
                a -= L[i, k] * L[j, k]
            if i == j:
                if a <= 0 or not cute.math.isfinite(a):
                    valid[0] = 0
                L[i, j] = cute.math.sqrt(max(a, 1e-30))
            else:
                L[i, j] = a / L[j, j]
    for col in cutlass.range_constexpr(6):
        for i in cutlass.range_constexpr(6):
            a = cutlass.Float32(cutlass.Float32(i == col))
            for j in cutlass.range_constexpr(i):
                a -= L[i, j] * V[j, col]
            V[i, col] = a / L[i, i]
    for i in cutlass.range_constexpr(6):
        for j in cutlass.range_constexpr(6):
            inv[i, j] = 0.0
            for k in cutlass.range_constexpr(6):
                inv[i, j] += V[k, i] * V[k, j]


@cute.jit
def pair_ownership(I, ids, result):
    result[0], result[1] = 0, 1
    # Bit 0 is the free-DOF flag. Bit 1 marks a prescribed deforming collider.
    # Keep cloth–collider contact while omitting constraints with no free side.
    flags = I[Field.particle_flags]
    prescribed = cutlass.Boolean(True)
    group = I[flags + ids[0]] >> 2
    internal = group != 0
    for h in cutlass.range_constexpr(4):
        value = I[flags + ids[h]]
        prescribed = prescribed and (value & 2 != 0)
        internal = internal and (value >> 2 == group)
    if prescribed or internal:
        result[0] = 1
    if I[Field.collision_vertex_mask] != 0:
        for h in cutlass.range_constexpr(4):
            if I[I[Field.collision_vertex_mask] + ids[h]] == 0:
                result[0] = 1
    if I[Field.body_count] > 0:
        owner = I[I[Field.vertex_body] + ids[0]]
        same = cutlass.Boolean(owner >= 0)
        for h in cutlass.range_constexpr(4):
            other = I[I[Field.vertex_body] + ids[h]]
            if other != owner:
                same = False
            if other >= 0:
                result[1] = 0
        result[0] = max(result[0], cutlass.Int32(same))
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


@cute.jit
def corner_position(Data, Pose, Q, world, slot, corner, vertex, out):
    body = cutlass.Int32(-1)
    if cute.size(Data, mode=[1]) > 16:
        body = cutlass.Int32(Data[world, 16 + corner, slot]) - 1
    if body >= 0:
        R = cute.make_rmem_tensor(cute.make_ordered_layout((3, 3), order=(1, 0)), cutlass.Float32)
        pose_matrix(Pose, world, body, R)
        for i in cutlass.range_constexpr(3):
            out[i] = Pose[world, body, i]
            for j in cutlass.range_constexpr(3):
                out[i] += R[i, j] * Data[world, 20 + 3 * corner + j, slot]
    else:
        for i in cutlass.range_constexpr(3):
            out[i] = Q[vertex, i]


@cute.jit
def relative_position(Data, Pose, Q, Ids, Weights, world, slot, out):
    p = cute.make_rmem_tensor(cute.make_layout((3,)), cutlass.Float32)
    for i in cutlass.range_constexpr(3):
        out[i] = 0.0
    for corner in cutlass.range_constexpr(4):
        vertex = Ids[world, corner, slot]
        if vertex >= 0:
            corner_position(Data, Pose, Q, world, slot, corner, vertex, p)
            for i in cutlass.range_constexpr(3):
                out[i] += Weights[world, corner, slot] * p[i]


@cute.jit
def curve_fraction(c, kappa, budget, gamma, result):
    # Solve .5*kappa*a*a + c*a <= budget. The stable branch avoids
    # cancellation at small budgets; a negative initial budget is not feasible.
    result[0] = 1.0
    if budget < 0:
        result[0] = 0.0
    elif c + 0.5 * kappa > budget:
        root = cutlass.Float32(1.0)
        if kappa > 0:
            d = cute.math.sqrt(c * c + 2 * kappa * budget)
            if c >= 0:
                root = 2 * budget / max(d + c, 1e-30)
            else:
                root = (d - c) / kappa
        elif c > 0:
            root = budget / c
        result[0] = max(0.0, min(1.0, min(gamma * root, root - 1e-3)))


@cute.jit
def inverse_frame(A, inverse, valid):
    det = cutlass.Float32(0.0)
    for i in cutlass.range_constexpr(3):
        j, k = (i + 1) % 3, (i + 2) % 3
        det += A[0, i] * (A[1, j] * A[2, k] - A[1, k] * A[2, j])
    valid[0] = cutlass.Int32(det > 1e-12)
    denominator = (det if valid[0] != 0 else 1.0)
    for i in cutlass.range_constexpr(3):
        for j in cutlass.range_constexpr(3):
            inverse[i, j] = cofactor(A, j, i) / denominator
