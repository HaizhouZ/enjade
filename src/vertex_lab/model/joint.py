# ruff: noqa: E741
"""Small joint rows contribute to the existing rigid PCG without a global matrix."""

import tilelang.language.common as T

from vertex_lab.aot.declarations import variants
from vertex_lab.common.arguments import arguments
from vertex_lab.common.math import sym_index
from vertex_lab.model.body_math import quaternion_matrix
from vertex_lab.model.data import JointState


@variants(("begin",), ("prepare",), ("dual",), ("commit",))
def joint_state_program(mode):
    worlds, bodies, joints, nf = T.dynamic("worlds bodies joints nf")

    dimensions = dict(worlds=worlds, bodies=bodies, joints=joints)

    @T.prim_func
    def main():
        inputs = arguments(Pose=T.Tensor((worlds, bodies, 7), "float32"))
        joint_state = JointState.declare(
            dimensions,
            (
                "ids",
                "frames",
                "params",
                "control",
                "values",
                "multiplier",
                "jacobian",
                "weight",
                "response",
                "error",
            ),
        )
        inputs2 = arguments(
            F=T.Tensor((worlds, nf), "float32"),
            Diagnostic=T.Tensor((worlds, 3), "int32"),
            Status=T.Tensor((worlds, 3), "int32"),
            dt_offset=T.int32,
        )
        with T.Kernel(joints, worlds, threads=32) as (joint, w):
            for lane in T.Parallel(1):
                if lane == 0:
                    C = T.alloc_local((12,), "float32")
                    J = T.alloc_local((12, 12), "float32")
                    q = T.alloc_local((1,), "float32")
                    g = T.alloc_local((12,), "float32")
                    valid = T.alloc_local((1,), "int32")
                    joint_geometry_gpu(
                        inputs.Pose, joint_state, w, joint, C, J, q, g, valid
                    )
                    dt = inputs2.F[w, inputs2.dt_offset]
                    angle = T.alloc_var("float32", init=q[0])
                    if joint_state.ids[joint, 2] == 1:
                        reference = (
                            joint_state.values[w, joint, 0]
                            if mode == "begin"
                            else joint_state.values[w, joint, 1]
                        )
                        delta = angle - reference
                        angle = reference + T.atan2(T.sin(delta), T.cos(delta))
                    if valid[0] == 0:
                        T.atomic_add(inputs2.Diagnostic[w, 0], 1)
                    if mode == "begin":
                        joint_state.values[w, joint, 1] = joint_state.values[
                            w, joint, 0
                        ]
                        for r in T.unroll(12):
                            joint_state.multiplier[w, joint, r] *= joint_state.params[
                                w, joint, 2
                            ]
                    elif mode == "prepare":
                        for r in T.unroll(12):
                            joint_state.weight[w, joint, r] = joint_state.params[
                                w, joint, 1
                            ]
                            joint_state.response[w, joint, r] = (
                                -joint_state.multiplier[w, joint, r]
                                - joint_state.params[w, joint, 1] * C[r]
                            )
                            for a in T.unroll(12):
                                joint_state.jacobian[w, joint, r, a] = J[r, a]
                        kp, kd = (
                            joint_state.control[w, joint, 3],
                            joint_state.control[w, joint, 4],
                        )
                        joint_state.weight[w, joint, 12] = kp + kd / dt
                        joint_state.response[w, joint, 12] = (
                            joint_state.control[w, joint, 2]
                            - kp * (angle - joint_state.control[w, joint, 0])
                            - kd
                            * (
                                (angle - joint_state.values[w, joint, 1]) / dt
                                - joint_state.control[w, joint, 1]
                            )
                        )
                        for a in T.unroll(12):
                            joint_state.jacobian[w, joint, 12, a] = g[a]
                    elif mode == "dual":
                        if (
                            inputs2.Status[w, 2] == 0
                            and inputs2.Diagnostic[w, 0] == 0
                            and inputs2.Diagnostic[w, 1] == 0
                            and inputs2.Diagnostic[w, 2] == 0
                        ):
                            for r in T.unroll(12):
                                joint_state.multiplier[w, joint, r] += (
                                    joint_state.params[w, joint, 1] * C[r]
                                )
                    elif mode == "commit":
                        if inputs2.Status[w, 2] == 0:
                            joint_state.values[w, joint, 0] = angle
                            joint_state.values[w, joint, 2] = (
                                angle - joint_state.values[w, joint, 1]
                            ) / dt
                            for r in T.unroll(12):
                                joint_state.error[w, joint, r] = C[r]

    return main


@T.macro
def joint_action_row(joint_state, Direction, soft_n, joint, w, r, out):
    out[0] = 0
    for s in T.unroll(2):
        body = joint_state.ids[joint, s]
        if body >= 0:
            for a in T.unroll(6):
                out[0] += (
                    joint_state.jacobian[w, joint, r, 6 * s + a]
                    * Direction[soft_n + 2 * body + a // 3, a % 3, w]
                )
    out[0] *= joint_state.weight[w, joint, r]


@variants(("init",), ("action",))
def joint_contribute_program(mode):
    worlds, joints, size = T.dynamic("worlds joints size")

    dimensions = dict(worlds=worlds, joints=joints)

    @T.prim_func
    def main():
        joint_state = JointState.declare(
            dimensions,
            (
                "ids",
                "jacobian",
                "weight",
                "response",
            ),
        )
        inputs = arguments(Direction=T.Tensor((size, 3, worlds), "float32"))
        joint_state2 = JointState.declare(dimensions, ("partial",))
        inputs2 = arguments(soft_n=T.int32)
        with T.Kernel(joints, worlds, threads=32) as (joint, w):
            for lane in T.Parallel(1):
                if lane == 0:
                    value = T.alloc_local((2, 27), "float32")
                    for s in T.unroll(2):
                        for a in T.unroll(27):
                            value[s, a] = 0
                    for r in T.serial(13):
                        force = T.alloc_var(
                            "float32", init=joint_state.response[w, joint, r]
                        )
                        if mode != "init":
                            row_action = T.alloc_local((1,), "float32")
                            joint_action_row(
                                joint_state,
                                inputs.Direction,
                                inputs2.soft_n,
                                joint,
                                w,
                                r,
                                row_action,
                            )
                            force = row_action[0]
                        for s in T.unroll(2):
                            for a in T.unroll(6):
                                value[s, a] += (
                                    joint_state.jacobian[w, joint, r, 6 * s + a] * force
                                )
                                if mode == "init":
                                    for b in T.unroll(a, 6):
                                        value[s, 6 + sym_index(a, b, 6)] += (
                                            joint_state.weight[w, joint, r]
                                            * joint_state.jacobian[
                                                w, joint, r, 6 * s + a
                                            ]
                                            * joint_state.jacobian[
                                                w, joint, r, 6 * s + b
                                            ]
                                        )
                    for s in T.unroll(2):
                        for a in T.unroll(27 if mode == "init" else 6):
                            joint_state2.partial[w, 2 * joint + s, a] = value[s, a]

    return main


@T.macro
def joint_geometry_gpu(Pose, joint_state, w, joint, C, J, coordinate, drive, valid):
    point = T.alloc_local((2, 3), "float32")
    lever = T.alloc_local((2, 3), "float32")
    axes = T.alloc_local((2, 3, 3), "float32")
    for side in T.unroll(2):
        body = joint_state.ids[joint, side]
        q = T.alloc_local((4,), "float32")
        R = T.alloc_local((3, 3), "float32")
        U = T.alloc_local((3, 3), "float32")
        for i in T.unroll(4):
            q[i] = T.if_then_else(
                body >= 0, Pose[w, T.max(body, 0), 3 + i], T.float32(i == 0)
            )
        quaternion_matrix(q, R)
        for i in T.unroll(4):
            q[i] = joint_state.frames[w, joint, side, 3 + i]
        quaternion_matrix(q, U)
        for i in T.unroll(3):
            lever[side, i] = 0
            for k in T.unroll(3):
                lever[side, i] += R[i, k] * joint_state.frames[w, joint, side, k]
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
    kind = joint_state.ids[joint, 2]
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
                ell = joint_state.params[w, joint, 0]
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
