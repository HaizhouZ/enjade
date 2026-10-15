"""Device joint trajectories and the existing tree gravity feedforward."""

import tilelang.language as T
from itertools import product

from vertex_lab.aot.declarations import variants
from vertex_lab.common.arguments import arguments
from vertex_lab.model.body_math import quaternion_matrix
from vertex_lab.model.data import JointDrive, JointState


@variants(())
def joint_descendants_program():
    joints, bodies = T.dynamic("joints bodies")

    @T.prim_func
    def main(
        Ids: T.Tensor((joints, 3), "int32"),
        Scratch: T.Tensor((joints, bodies), "int32"),
        Descendants: T.Tensor((joints, bodies + 1), "int32"),
    ):
        with T.Kernel(joints, threads=32) as joint:
            for lane in T.Parallel(1):
                Scratch[joint, 0] = Ids[joint, 1]
                pending = T.alloc_var("int32", init=1)
                visited = T.alloc_var("int32", init=0)
                valid = T.alloc_var("bool", init=True)
                while pending > 0 and visited < bodies and valid:
                    pending -= 1
                    body = T.alloc_var("int32", init=Scratch[joint, pending])
                    Descendants[joint, visited] = body
                    visited += 1
                    for child in T.serial(joints):
                        if Ids[child, 0] == body:
                            if pending < bodies:
                                Scratch[joint, pending] = Ids[child, 1]
                                pending += 1
                            else:
                                valid = False
                Descendants[joint, bodies] = T.if_then_else(
                    valid and pending == 0, visited, -1
                )

    return main


@T.macro
def trajectory_position(drive, joint, time, result):
    result[0] = drive.targets[drive.keys.shape[0] - 1, joint]
    found = T.alloc_var("bool", init=False)
    for key in T.serial(drive.keys.shape[0] - 1):
        if not found and time <= drive.keys[key + 1]:
            duration = drive.keys[key + 1] - drive.keys[key]
            a = T.alloc_var(
                "float64",
                init=T.min(
                    T.float64(1),
                    T.max(T.float64(0), (time - drive.keys[key]) / duration),
                ),
            )
            a = a * a * (3 - 2 * a)
            result[0] = (1 - a) * drive.targets[key, joint] + a * drive.targets[
                key + 1, joint
            ]
            found = True


@variants(*product((False, True), repeat=3))
def joint_drive_program(gravity_compensation, sampled=False, update_velocity=True):
    worlds, joints, bodies, keys = T.dynamic("worlds joints bodies keys")
    dimensions = dict(worlds=worlds, joints=joints, bodies=bodies, keys=keys)

    @T.prim_func
    def main():
        drive = JointDrive.declare(
            dimensions,
            tuple(
                name for name in JointDrive.schema() if not sampled or name != "keys"
            ),
        )
        state = JointState.declare(dimensions, ("ids", "frames", "control"))
        params = arguments(Status=T.Tensor((worlds, 3), "int32"), dt=T.float64)
        with T.Kernel(joints, worlds, threads=32) as (joint, w):
            for lane in T.Parallel(1):
                valid = T.alloc_var("bool", init=True)
                if sampled:
                    valid = drive.clock[1] + 1 < keys
                else:
                    for key in T.serial(keys):
                        if not T.call_extern(
                            "bool", "isfinite", drive.keys[key]
                        ) or not T.call_extern(
                            "bool", "isfinite", drive.targets[key, joint]
                        ):
                            valid = False
                        if key > 0:
                            if drive.keys[key] <= drive.keys[key - 1]:
                                valid = False
                if gravity_compensation:
                    if drive.descendants[joint, bodies] < 0:
                        valid = False
                if not valid:
                    T.atomic_or(params.Status[w, 2], 2)
                else:
                    time = T.float64(drive.clock[1] + 1) * params.dt
                    previous = T.float64(drive.clock[1]) * params.dt
                    target = T.alloc_local((1,), "float64")
                    old_target = T.alloc_local((1,), "float64")
                    if sampled:
                        target[0] = drive.targets[drive.clock[1] + 1, joint]
                        old_target[0] = drive.targets[drive.clock[1], joint]
                    else:
                        trajectory_position(drive, joint, time, target)
                        trajectory_position(drive, joint, previous, old_target)
                    state.control[w, joint, 0] = T.float32(target[0])
                    if update_velocity:
                        state.control[w, joint, 1] = T.float32(
                            (target[0] - old_target[0]) / params.dt
                        )
                    if gravity_compensation:
                        q = T.alloc_local((4,), "float64")
                        R = T.alloc_local((3, 3), "float64")
                        U = T.alloc_local((3, 3), "float64")
                        parent = state.ids[joint, 0]
                        for k in T.unroll(4):
                            q[k] = T.if_then_else(
                                parent >= 0,
                                T.float64(drive.pose[w, T.max(parent, 0), 3 + k]),
                                T.float64(k == 0),
                            )
                        quaternion_matrix(q, R)
                        for k in T.unroll(4):
                            q[k] = T.float64(state.frames[w, joint, 0, 3 + k])
                        quaternion_matrix(q, U)
                        axis = T.alloc_local((3,), "float64")
                        origin = T.alloc_local((3,), "float64")
                        force = T.alloc_local((3,), "float64")
                        torque = T.alloc_local((3,), "float64")
                        for k in T.unroll(3):
                            axis[k] = 0
                            origin[k] = T.if_then_else(
                                parent >= 0,
                                T.float64(drive.pose[w, T.max(parent, 0), k]),
                                T.float64(0),
                            )
                            force[k], torque[k] = 0, 0
                            for a in T.unroll(3):
                                axis[k] += R[k, a] * U[a, 2]
                                origin[k] += R[k, a] * T.float64(
                                    state.frames[w, joint, 0, a]
                                )
                        for row in T.serial(drive.descendants[joint, bodies]):
                            body = drive.descendants[joint, row]
                            f = T.alloc_local((3,), "float64")
                            r = T.alloc_local((3,), "float64")
                            for k in T.unroll(3):
                                f[k] = drive.masses[w, body] * drive.gravity[w, k]
                                r[k] = T.float64(drive.pose[w, body, k]) - origin[k]
                                force[k] += f[k]
                            for k in T.unroll(3):
                                torque[k] += (
                                    r[(k + 1) % 3] * f[(k + 2) % 3]
                                    - r[(k + 2) % 3] * f[(k + 1) % 3]
                                )
                        effort = T.alloc_var("float64", init=0)
                        for k in T.unroll(3):
                            effort -= axis[k] * (
                                force[k] if state.ids[joint, 2] == 2 else torque[k]
                            )
                        state.control[w, joint, 2] = T.float32(effort)

    return main


@variants(())
def kinematic_drive_program():
    from vertex_lab.model.body_math import quaternion_multiply

    worlds, bodies, joints, keys, movable = T.dynamic(
        "worlds bodies joints keys movable"
    )

    @T.prim_func
    def main():
        state = JointState.declare(
            dict(worlds=worlds, joints=joints), ("ids", "frames", "control")
        )
        inputs = arguments(
            Clock=T.Tensor((4,), "int32"),
            References=T.Tensor((keys, movable), "float64"),
            Target=T.Tensor((worlds, bodies, 7), "float32"),
            Status=T.Tensor((worlds, 3), "int32"),
            steps_per_key=T.int32,
            dt=T.float64,
        )
        with T.Kernel(worlds, threads=32) as w:
            if T.get_thread_binding() == 0:
                key = inputs.Clock[1] // inputs.steps_per_key
                alpha = (
                    T.float64(inputs.Clock[1] % inputs.steps_per_key + 1)
                    / inputs.steps_per_key
                )
                if key + 1 >= keys:
                    T.atomic_or(inputs.Status[w, 2], 2)
                else:
                    column = T.alloc_var("int32", init=0)
                    parent_q = T.alloc_local((4,), "float64")
                    frame_q = T.alloc_local((4,), "float64")
                    turn = T.alloc_local((4,), "float64")
                    inverse = T.alloc_local((4,), "float64")
                    child_q = T.alloc_local((4,), "float64")
                    temporary = T.alloc_local((4,), "float64")
                    parent_r = T.alloc_local((3, 3), "float64")
                    frame_r = T.alloc_local((3, 3), "float64")
                    child_r = T.alloc_local((3, 3), "float64")
                    for joint in T.serial(joints):
                        parent, child, kind = (
                            state.ids[joint, 0],
                            state.ids[joint, 1],
                            state.ids[joint, 2],
                        )
                        angle = T.alloc_var("float64", init=0)
                        if kind != 0:
                            old, following = (
                                inputs.References[key, column],
                                inputs.References[key + 1, column],
                            )
                            angle = old + alpha * (following - old)
                            state.control[w, joint, 0] = T.float32(angle)
                            state.control[w, joint, 1] = T.float32(
                                (following - old) / (inputs.steps_per_key * inputs.dt)
                            )
                            column += 1
                        for k in T.unroll(4):
                            parent_q[k] = T.float64(inputs.Target[w, parent, 3 + k])
                            temporary[k] = T.float64(state.frames[w, joint, 0, 3 + k])
                            inverse[k] = T.float64(
                                state.frames[w, joint, 1, 3 + k]
                            ) * T.if_then_else(k == 0, 1, -1)
                            turn[k] = T.float64(k == 0)
                        quaternion_matrix(parent_q, parent_r)
                        quaternion_multiply(parent_q, temporary, frame_q)
                        quaternion_matrix(frame_q, frame_r)
                        if kind == 1:
                            turn[0], turn[3] = T.cos(angle / 2), T.sin(angle / 2)
                        quaternion_multiply(frame_q, turn, temporary)
                        quaternion_multiply(temporary, inverse, child_q)
                        norm = T.sqrt(
                            child_q[0] * child_q[0]
                            + child_q[1] * child_q[1]
                            + child_q[2] * child_q[2]
                            + child_q[3] * child_q[3]
                        )
                        for k in T.unroll(4):
                            child_q[k] /= norm
                            inputs.Target[w, child, 3 + k] = T.float32(child_q[k])
                        quaternion_matrix(child_q, child_r)
                        for k in T.unroll(3):
                            value = T.alloc_var(
                                "float64", init=T.float64(inputs.Target[w, parent, k])
                            )
                            for axis in T.unroll(3):
                                value += parent_r[k, axis] * T.float64(
                                    state.frames[w, joint, 0, axis]
                                ) - child_r[k, axis] * T.float64(
                                    state.frames[w, joint, 1, axis]
                                )
                            if kind == 2:
                                value += frame_r[k, 2] * angle
                            inputs.Target[w, child, k] = T.float32(value)

    return main
