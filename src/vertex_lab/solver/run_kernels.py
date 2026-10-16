"""Device clock, error latch and trajectory output for multi-step graph execution."""

import tilelang.language as T

from vertex_lab.aot.backend import set_conditional
from vertex_lab.aot.declarations import variants
from vertex_lab.common.arguments import arguments
from vertex_lab.common.fields import Field
from vertex_lab.solver.data import RunRecording


@variants(("begin",), ("finish",))
def run_control_program(mode):
    @T.prim_func
    def main(
        State: T.Tensor((4,), "int32"),
        Request: T.Tensor((1,), "int32"),
        handle: T.int64,
        record_limit: T.int32,
    ):
        with T.Kernel(1, threads=32):
            for lane in T.Parallel(1):
                if mode == "begin":
                    State[0] = Request[0]
                    if State[0] <= 0 or (
                        record_limit >= 0 and State[0] > record_limit - State[1]
                    ):
                        State[2] = State[2] | 64
                        if State[3] == 0:
                            State[3] = State[1] + 1
                else:
                    State[0] -= 1
                    if State[2] == 0:
                        State[1] += 1
                active = T.Cast("uint32", State[0] > 0 and State[2] == 0)
                set_conditional(handle, active)

    return main


@variants(())
def run_latch_program():
    worlds = T.dynamic("worlds")

    @T.prim_func
    def main(
        Counts: T.Tensor((worlds, 3), "int32"),
        State: T.Tensor((4,), "int32"),
    ):
        with T.Kernel(1, threads=32):
            for w in T.Parallel(worlds):
                if Counts[w, 2] != 0:
                    T.atomic_or(State[2], Counts[w, 2])
                    T.atomic_max(State[3], State[1] + 1)

    return main


@variants(())
def run_record_program():
    n, bodies, joints, frames = T.dynamic("n bodies joints frames")
    dims = dict(n=n, bodies=bodies, joints=joints, frames=frames)

    @T.prim_func
    def main():
        source = arguments(
            Q=T.Tensor((n, 3), "float32"),
            Pose=T.Tensor((bodies, 7), "float32"),
            Control=T.Tensor((joints, 5), "float32"),
            JointState=T.Tensor((joints, 3), "float32"),
            JointError=T.Tensor((joints, 12), "float32"),
            State=T.Tensor((4,), "int32"),
        )
        record = RunRecording.declare(
            dims, ("positions", "poses", "controls", "joint_states", "joint_errors")
        )
        params = arguments(initial=T.int32)
        total = T.max(n * 3, T.max(bodies * 7, joints * 12))
        with T.Kernel(T.ceildiv(total, 128), threads=128) as block:
            for lane in T.Parallel(128):
                index = block * 128 + lane
                frame = source.State[1] + 1 - params.initial
                if frame < frames and source.State[2] == 0:
                    if index < n * 3:
                        record.positions[frame, index // 3, index % 3] = source.Q[
                            index // 3, index % 3
                        ]
                    if index < bodies * 7:
                        record.poses[frame, index // 7, index % 7] = source.Pose[
                            index // 7, index % 7
                        ]
                    if index < joints * 5:
                        record.controls[frame, index // 5, index % 5] = source.Control[
                            index // 5, index % 5
                        ]
                    if index < joints * 3:
                        record.joint_states[frame, index // 3, index % 3] = (
                            source.JointState[index // 3, index % 3]
                        )
                    if index < joints * 12:
                        record.joint_errors[frame, index // 12, index % 12] = (
                            source.JointError[index // 12, index % 12]
                        )

    return main


@variants(())
def run_contact_summary_program():
    n, ni, bodies, cap, planes, fields, frames = T.dynamic(
        "n ni bodies cap planes fields frames"
    )
    dims = dict(n=n, bodies=bodies, frames=frames)

    @T.prim_func
    def main():
        source = arguments(
            I=T.Tensor((ni,), "int32"),
            Ids=T.Tensor((4, cap), "int32"),
            Weights=T.Tensor((4, cap), "float32"),
            History=T.Tensor((cap, 8), "float32"),
            Rows=T.Tensor((cap,), "int32"),
            Control=T.Tensor((4,), "int32"),
            PlaneState=T.Tensor((planes, n, fields, 1), "float32"),
            PlaneActive=T.Tensor((planes, n, 1), "int32"),
            PlaneTable=T.Tensor((1, planes, 22), "float32"),
            State=T.Tensor((4,), "int32"),
        )
        record = RunRecording.declare(
            dims, ("body_loads", "body_forces", "body_contacts", "plane_load")
        )
        params = arguments(plane_count=T.int32, initial=T.int32)
        with T.Kernel(bodies + 1, threads=128) as body:
            load = T.alloc_fragment((128,), "float32")
            force = T.alloc_fragment((3, 128), "float32")
            contacts = T.alloc_fragment((128,), "int32")
            total = T.alloc_fragment((1,), "float32")
            count = T.alloc_fragment((1,), "int32")
            total_force = T.alloc_fragment((3,), "float32")
            T.clear(load)
            T.clear(force)
            T.clear(contacts)
            if body < bodies and source.State[2] == 0:
                for block in T.serial(T.ceildiv(T.min(source.Control[1], cap), 128)):
                    for lane in T.Parallel(128):
                        row = block * 128 + lane
                        if row < T.min(source.Control[1], cap):
                            slot = source.Rows[row]
                            soft = T.alloc_var("bool", init=False)
                            owned = T.alloc_var("bool", init=False)
                            nonzero = T.alloc_var("int32", init=0)
                            weight = T.alloc_var("float32", init=0)
                            for h in T.unroll(4):
                                vertex = source.Ids[h, slot]
                                if source.Weights[h, slot] != 0:
                                    nonzero += 1
                                if vertex >= 0:
                                    owner = source.I[
                                        source.I[Field.vertex_body] + vertex
                                    ]
                                    soft = soft or owner < 0
                                    owned = owned or owner == body
                                    if owner == body:
                                        weight += source.Weights[h, slot]
                            if soft and owned and nonzero > 1:
                                value = T.alloc_var("float32", init=0)
                                for k in T.unroll(3):
                                    value += (
                                        source.History[slot, k]
                                        * source.History[slot, 4 + k]
                                    )
                                value = T.max(T.float32(0), value)
                                load[lane] += value
                                contacts[lane] += T.Cast("int32", value > 1e-6)
                                for k in T.unroll(3):
                                    force[k, lane] += (
                                        weight * value * source.History[slot, 4 + k]
                                    )
            elif body == bodies and source.State[2] == 0:
                for p in T.serial(params.plane_count):
                    for block in T.serial(
                        T.ceildiv(source.I[Field.soft_vertex_count], 128)
                    ):
                        for lane in T.Parallel(128):
                            vertex = block * 128 + lane
                            if vertex < source.I[Field.soft_vertex_count]:
                                if source.PlaneActive[p, vertex, 0] != 0:
                                    value = T.alloc_var("float32", init=0)
                                    for k in T.unroll(3):
                                        value += (
                                            source.PlaneState[p, vertex, k, 0]
                                            * source.PlaneTable[0, p, k]
                                        )
                                    load[lane] += T.max(T.float32(0), value)
            frame = source.State[1] + 1 - params.initial
            T.reduce_sum(load, total, dim=0)
            T.reduce_sum(contacts, count, dim=0)
            if source.State[2] == 0 and frame < frames:
                for once in T.Parallel(1):
                    if body < bodies:
                        record.body_loads[frame, body] = total[0]
                        record.body_contacts[frame, body] = count[0]
                    else:
                        record.plane_load[frame, 0] = total[0]
            T.reduce_sum(force, total_force, dim=1)
            for k in T.unroll(3):
                if source.State[2] == 0 and frame < frames:
                    for once in T.Parallel(1):
                        if body < bodies:
                            record.body_forces[frame, body, k] = total_force[k]

    return main
