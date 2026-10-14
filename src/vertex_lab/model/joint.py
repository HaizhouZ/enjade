# ruff: noqa: E741
"""Small joint rows contribute to the existing rigid PCG without a global matrix."""

from vertex_lab.aot.declarations import variants
import tilelang.language.common as T
from vertex_lab.common.math import sym_index
from vertex_lab.model.body_math import quaternion_matrix


@variants(("begin",), ("prepare",), ("dual",), ("commit",))
def joint_state_program(mode):
    worlds, bodies, joints, nf = (
        T.dynamic(name) for name in ("worlds", "bodies", "joints", "nf")
    )

    @T.prim_func
    def main(
        Pose: T.Tensor((worlds, bodies, 7), "float32"),
        Ids: T.Tensor((joints, 3), "int32"),
        Frames: T.Tensor((worlds, joints, 2, 7), "float32"),
        Params: T.Tensor((worlds, joints, 3), "float32"),
        Control: T.Tensor((worlds, joints, 5), "float32"),
        State: T.Tensor((worlds, joints, 3), "float32"),
        Multiplier: T.Tensor((worlds, joints, 12), "float32"),
        Jacobian: T.Tensor((worlds, joints, 13, 12), "float32"),
        Weight: T.Tensor((worlds, joints, 13), "float32"),
        Response: T.Tensor((worlds, joints, 13), "float32"),
        Error: T.Tensor((worlds, joints, 12), "float32"),
        F: T.Tensor((worlds, nf), "float32"),
        Diagnostic: T.Tensor((worlds, 3), "int32"),
        Status: T.Tensor((worlds, 3), "int32"),
        dt_offset: T.int32,
    ):
        with T.Kernel(joints, worlds, threads=32) as (joint, w):
            for lane in T.Parallel(1):
                if lane == 0:
                    C = T.alloc_local((12,), "float32")
                    J = T.alloc_local((12, 12), "float32")
                    q = T.alloc_local((1,), "float32")
                    g = T.alloc_local((12,), "float32")
                    valid = T.alloc_local((1,), "int32")
                    joint_geometry_gpu(
                        Pose, Ids, Frames, Params, w, joint, C, J, q, g, valid
                    )
                    dt = F[w, dt_offset]
                    angle = T.alloc_var("float32", init=q[0])
                    if Ids[joint, 2] == 1:
                        reference = (
                            State[w, joint, 0]
                            if mode == "begin"
                            else State[w, joint, 1]
                        )
                        delta = angle - reference
                        angle = reference + T.atan2(T.sin(delta), T.cos(delta))
                    if valid[0] == 0:
                        T.atomic_add(Diagnostic[w, 0], 1)
                    if mode == "begin":
                        State[w, joint, 1] = State[w, joint, 0]
                        for r in T.unroll(12):
                            Multiplier[w, joint, r] *= Params[w, joint, 2]
                    elif mode == "prepare":
                        for r in T.unroll(12):
                            Weight[w, joint, r] = Params[w, joint, 1]
                            Response[w, joint, r] = (
                                -Multiplier[w, joint, r] - Params[w, joint, 1] * C[r]
                            )
                            for a in T.unroll(12):
                                Jacobian[w, joint, r, a] = J[r, a]
                        kp, kd = Control[w, joint, 3], Control[w, joint, 4]
                        Weight[w, joint, 12] = kp + kd / dt
                        Response[w, joint, 12] = (
                            Control[w, joint, 2]
                            - kp * (angle - Control[w, joint, 0])
                            - kd
                            * ((angle - State[w, joint, 1]) / dt - Control[w, joint, 1])
                        )
                        for a in T.unroll(12):
                            Jacobian[w, joint, 12, a] = g[a]
                    elif mode == "dual":
                        if (
                            Status[w, 2] == 0
                            and Diagnostic[w, 0] == 0
                            and Diagnostic[w, 1] == 0
                            and Diagnostic[w, 2] == 0
                        ):
                            for r in T.unroll(12):
                                Multiplier[w, joint, r] += Params[w, joint, 1] * C[r]
                    elif mode == "commit":
                        if Status[w, 2] == 0:
                            State[w, joint, 0] = angle
                            State[w, joint, 2] = (angle - State[w, joint, 1]) / dt
                            for r in T.unroll(12):
                                Error[w, joint, r] = C[r]

    return main


@T.macro
def joint_action_row(Ids, Jacobian, Weight, Direction, soft_n, joint, w, r, out):
    out[0] = 0
    for s in T.unroll(2):
        body = Ids[joint, s]
        if body >= 0:
            for a in T.unroll(6):
                out[0] += (
                    Jacobian[w, joint, r, 6 * s + a]
                    * Direction[soft_n + 2 * body + a // 3, a % 3, w]
                )
    out[0] *= Weight[w, joint, r]


@variants(("init",), ("action",))
def joint_contribute_program(mode):
    worlds, joints, size = (T.dynamic(name) for name in ("worlds", "joints", "size"))

    @T.prim_func
    def main(
        Ids: T.Tensor((joints, 3), "int32"),
        Jacobian: T.Tensor((worlds, joints, 13, 12), "float32"),
        Weight: T.Tensor((worlds, joints, 13), "float32"),
        Response: T.Tensor((worlds, joints, 13), "float32"),
        Direction: T.Tensor((size, 3, worlds), "float32"),
        Partial: T.Tensor((worlds, 2 * joints, 27), "float32"),
        soft_n: T.int32,
    ):
        with T.Kernel(joints, worlds, threads=32) as (joint, w):
            for lane in T.Parallel(1):
                if lane == 0:
                    value = T.alloc_local((2, 27), "float32")
                    for s in T.unroll(2):
                        for a in T.unroll(27):
                            value[s, a] = 0
                    for r in T.serial(13):
                        force = T.alloc_var("float32", init=Response[w, joint, r])
                        if mode != "init":
                            row_action = T.alloc_local((1,), "float32")
                            joint_action_row(
                                Ids,
                                Jacobian,
                                Weight,
                                Direction,
                                soft_n,
                                joint,
                                w,
                                r,
                                row_action,
                            )
                            force = row_action[0]
                        for s in T.unroll(2):
                            for a in T.unroll(6):
                                value[s, a] += Jacobian[w, joint, r, 6 * s + a] * force
                                if mode == "init":
                                    for b in T.unroll(a, 6):
                                        value[s, 6 + sym_index(a, b, 6)] += (
                                            Weight[w, joint, r]
                                            * Jacobian[w, joint, r, 6 * s + a]
                                            * Jacobian[w, joint, r, 6 * s + b]
                                        )
                    for s in T.unroll(2):
                        for a in T.unroll(27 if mode == "init" else 6):
                            Partial[w, 2 * joint + s, a] = value[s, a]

    return main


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
