# ruff: noqa: E741
"""Joint residuals and exact row Jacobians in world-left body coordinates."""

import tilelang.language.common as T
from vertex_lab.model.tile_body_math import quaternion_matrix


@T.macro
def joint_geometry_gpu(
    Pose, Ids, Frames, Params, w, joint, C, J, coordinate, drive, valid
):
    point = T.alloc_local((2, 3), "float32")
    lever = T.alloc_local((2, 3), "float32")
    axes = T.alloc_local((2, 3, 3), "float32")
    for side in T.unroll(2):
        body = Ids[joint, side]
        q = T.alloc_local((4,), "float32")
        R = T.alloc_local((3, 3), "float32")
        U = T.alloc_local((3, 3), "float32")
        for i in T.unroll(4):
            q[i] = T.if_then_else(
                body >= 0, Pose[w, T.max(body, 0), 3 + i], T.float32(i == 0)
            )
        quaternion_matrix(q, R)
        for i in T.unroll(4):
            q[i] = Frames[w, joint, side, 3 + i]
        quaternion_matrix(q, U)
        for i in T.unroll(3):
            lever[side, i] = 0
            for k in T.unroll(3):
                lever[side, i] += R[i, k] * Frames[w, joint, side, k]
            point[side, i] = lever[side, i] + T.if_then_else(
                body >= 0, Pose[w, T.max(body, 0), i], 0.0
            )
            for k in T.unroll(3):
                axes[side, i, k] = 0
                for h in T.unroll(3):
                    axes[side, i, k] += R[i, h] * U[h, k]
    d = T.alloc_local((3,), "float32")
    for i in T.unroll(3):
        d[i] = point[1, i] - point[0, i]
    for row in T.unroll(12):
        C[row], drive[row] = 0, 0
        for a in T.unroll(12):
            J[row, a] = 0
    kind = Ids[joint, 2]
    for i in T.unroll(3):
        j, k = (i + 1) % 3, (i + 2) % 3
        if kind != 2:
            C[i] = d[i]
            J[i, i], J[i, 6 + i] = -1, 1
            J[i, 3 + j], J[i, 3 + k] = -lever[0, k], lever[0, j]
            J[i, 9 + j], J[i, 9 + k] = lever[1, k], -lever[1, j]
        if kind == 0 or kind == 2 or (kind == 1 and i == 2):
            for a in T.unroll(3):
                b, c = (a + 1) % 3, (a + 2) % 3
                row = 3 + 3 * i + a
                ell = Params[w, joint, 0]
                C[row] = ell * (axes[1, a, i] - axes[0, a, i])
                J[row, 3 + b], J[row, 3 + c] = -ell * axes[0, c, i], ell * axes[0, b, i]
                J[row, 9 + b], J[row, 9 + c] = ell * axes[1, c, i], -ell * axes[1, b, i]
    coordinate[0] = 0
    valid[0] = 1
    if kind == 2:
        for axis in T.unroll(3):
            value = T.alloc_var("float32", init=0)
            for i in T.unroll(3):
                value += axes[0, i, axis] * d[i]
                j, k = (i + 1) % 3, (i + 2) % 3
                parent_rot = (
                    axes[0, j, axis] * d[k]
                    - axes[0, k, axis] * d[j]
                    - (lever[0, j] * axes[0, k, axis] - lever[0, k] * axes[0, j, axis])
                )
                child_rot = (
                    lever[1, j] * axes[0, k, axis] - lever[1, k] * axes[0, j, axis]
                )
                if axis < 2:
                    J[axis, i], J[axis, 6 + i] = -axes[0, i, axis], axes[0, i, axis]
                    J[axis, 3 + i], J[axis, 9 + i] = parent_rot, child_rot
                else:
                    drive[i], drive[6 + i] = -axes[0, i, axis], axes[0, i, axis]
                    drive[3 + i], drive[9 + i] = parent_rot, child_rot
            if axis < 2:
                C[axis] = value
            else:
                coordinate[0] = value
    elif kind == 1:
        x = T.alloc_var("float32", init=0)
        y = T.alloc_var("float32", init=0)
        for i in T.unroll(3):
            x += axes[0, i, 0] * axes[1, i, 0]
            y += axes[0, i, 1] * axes[1, i, 0]
        square = x * x + y * y
        if square < 1e-10:
            valid[0] = 0
        coordinate[0] = T.atan2(y, x)
        for i in T.unroll(3):
            j, k = (i + 1) % 3, (i + 2) % 3
            g = (
                x * (axes[1, j, 0] * axes[0, k, 1] - axes[1, k, 0] * axes[0, j, 1])
                - y * (axes[1, j, 0] * axes[0, k, 0] - axes[1, k, 0] * axes[0, j, 0])
            ) / T.max(square, 1e-10)
            drive[3 + i], drive[9 + i] = -g, g
