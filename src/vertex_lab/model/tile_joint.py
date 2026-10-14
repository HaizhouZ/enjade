# ruff: noqa: E741
"""Small joint rows contribute to the existing rigid PCG without a global matrix."""

import tilelang.language.common as T
from vertex_lab.model.tile_joint_math import joint_geometry_gpu
from vertex_lab.common.tile_math import sym_index


from vertex_lab.aot.kernel_api import (
    make_joint_state as make_joint_state,
    make_joint_contribute as make_joint_contribute,
)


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
