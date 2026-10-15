# ruff: noqa: E741
"""Joint geometry and coupled blocks, formed once for the shared BSR solve."""

import tilelang.language.common as T

from vertex_lab.aot.declarations import variants
from vertex_lab.common.arguments import arguments
from vertex_lab.common.math import sym_index
from vertex_lab.model.body_math import quaternion_matrix
from vertex_lab.model.data import JointState


@variants(("begin",), ("prepare",), ("dual",), ("commit",), policy="grouped_jit")
def joint_state_program(mode):
    worlds, bodies, joints, nf = T.dynamic("worlds bodies joints nf")
    dimensions = dict(worlds=worlds, bodies=bodies, joints=joints)
    fields = "ids frames params values".split()
    fields += {
        "begin": ["multiplier"],
        "prepare": ["control", "multiplier", "response", "partial", "cross"],
        "dual": ["multiplier"],
        "commit": ["error"],
    }[mode]

    @T.prim_func
    def main():
        inputs = arguments(Pose=T.Tensor((worlds, bodies, 7), "float32"))
        state = JointState.declare(dimensions, fields)
        p = arguments(
            F=T.Tensor((worlds, nf), "float32"),
            Diagnostic=T.Tensor((worlds, 3), "int32"),
            Status=T.Tensor((worlds, 3), "int32"),
            dt_offset=T.int32,
        )
        with T.Kernel(joints, worlds, threads=128 if mode == "prepare" else 32) as (
            joint,
            w,
        ):
            thread = T.get_thread_binding()
            if mode == "prepare":
                rows = T.alloc_shared((13, 12), "float32")
                weights = T.alloc_shared((13,), "float32")
                forces = T.alloc_shared((13,), "float32")
            if thread == 0:
                C = T.alloc_local((12,), "float32")
                J = rows if mode == "prepare" else T.alloc_local((12, 12), "float32")
                q = T.alloc_local((1,), "float32")
                g = T.alloc_local((12,), "float32")
                valid = T.alloc_local((1,), "int32")
                joint_geometry_gpu(inputs.Pose, state, w, joint, C, J, q, g, valid)
                dt = p.F[w, p.dt_offset]
                angle = T.alloc_var("float32", init=q[0])
                if state.ids[joint, 2] == 1:
                    reference = state.values[w, joint, 0 if mode == "begin" else 1]
                    delta = angle - reference
                    angle = reference + T.atan2(T.sin(delta), T.cos(delta))
                if valid[0] == 0:
                    T.atomic_add(p.Diagnostic[w, 0], 1)
                if mode == "begin":
                    state.values[w, joint, 1] = state.values[w, joint, 0]
                    for r in T.unroll(12):
                        state.multiplier[w, joint, r] *= state.params[w, joint, 2]
                elif mode == "prepare":
                    for r in T.unroll(12):
                        weights[r] = state.params[w, joint, 1]
                        forces[r] = (
                            -state.multiplier[w, joint, r]
                            - state.params[w, joint, 1] * C[r]
                        )
                    kp, kd = state.control[w, joint, 3], state.control[w, joint, 4]
                    weights[12] = kp + kd / dt
                    forces[12] = (
                        state.control[w, joint, 2]
                        - kp * (angle - state.control[w, joint, 0])
                        - kd
                        * (
                            (angle - state.values[w, joint, 1]) / dt
                            - state.control[w, joint, 1]
                        )
                    )
                    for a in T.unroll(12):
                        rows[12, a] = g[a]
                    for r in T.unroll(13):
                        state.response[w, joint, r] = forces[r]
                elif mode == "dual":
                    if (
                        p.Status[w, 2] == 0
                        and p.Diagnostic[w, 0] == 0
                        and p.Diagnostic[w, 1] == 0
                        and p.Diagnostic[w, 2] == 0
                    ):
                        for r in T.unroll(12):
                            state.multiplier[w, joint, r] += (
                                state.params[w, joint, 1] * C[r]
                            )
                elif mode == "commit":
                    if p.Status[w, 2] == 0:
                        state.values[w, joint, 0] = angle
                        state.values[w, joint, 2] = (
                            angle - state.values[w, joint, 1]
                        ) / dt
                        for r in T.unroll(12):
                            state.error[w, joint, r] = C[r]
            if mode == "prepare":
                T.sync_threads()
                value = T.alloc_var("float32", init=0)
                if thread < 72:
                    side, a, b = thread // 36, thread % 36 // 6, thread % 6
                    if a <= b:
                        for r in T.serial(13):
                            value += (
                                weights[r]
                                * rows[r, 6 * side + a]
                                * rows[r, 6 * side + b]
                            )
                        state.partial[w, 2 * joint + side, 6 + sym_index(a, b, 6)] = (
                            value
                        )
                elif thread < 108:
                    a, b = (thread - 72) // 6, (thread - 72) % 6
                    # Store the globally upper body block, preserving its product order.
                    side = T.int32(state.ids[joint, 0] > state.ids[joint, 1])
                    for r in T.serial(13):
                        value += (
                            rows[r, 6 * side + a]
                            * weights[r]
                            * rows[r, 6 * (1 - side) + b]
                        )
                    state.cross[w, joint, a, b] = value
                elif thread < 120:
                    dof = thread - 108
                    for r in T.serial(13):
                        value += rows[r, dof] * forces[r]
                    state.partial[w, 2 * joint + dof // 6, dof % 6] = value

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
