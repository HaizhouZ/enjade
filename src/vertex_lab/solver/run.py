"""One launch advances multiple physical frames without host iteration or reads."""

from __future__ import annotations

from functools import partialmethod

import tilelang.language as T

from vertex_lab.aot.backend import set_conditional
from vertex_lab.aot.declarations import export_methods, variants
from vertex_lab.common.fields import Field
from vertex_lab.solver.data import IntegrationData




class DeviceRunAlgo:

    def native(self, control=False):
        self.state = T.Tensor((4,), "int32")
        if control:
            from tvm.tirx import Var

            self.request = T.Tensor((1,), "int32")
            self.capacity = Var("capacity", "int32")








    @variants((), state=lambda owner: owner.native(control=True), bind=True)
    def begin(self, handle: T.int64 = 0):
        with T.Kernel(1, threads=32):
            for lane in T.Parallel(1):
                self.state[0] = self.request[0]
                if self.state[0] <= 0 or (
                    self.capacity > 0 and self.state[0] > self.capacity - self.state[1]
                ):
                    self.state[2] = self.state[2] | 64
                    if self.state[3] == 0:
                        self.state[3] = self.state[1] + 1
                active = T.Cast("uint32", self.state[0] > 0 and self.state[2] == 0)
                set_conditional(handle, active)

    @variants((), state=lambda owner: owner.native(control=True), bind=True)
    def finish(self, handle: T.int64 = 0):
        with T.Kernel(1, threads=32):
            for lane in T.Parallel(1):
                self.state[0] -= 1
                if self.state[2] == 0:
                    self.state[1] += 1
                active = T.Cast("uint32", self.state[0] > 0 and self.state[2] == 0)
                set_conditional(handle, active)

    @variants((), state=native, bind=True)
    def latch(self, counts: T.Tensor((T.dynamic("worlds"), 3), "int32") = None):
        worlds = counts.shape[0]
        with T.Kernel(1, threads=32):
            for w in T.Parallel(worlds):
                if counts[w, 2] != 0:
                    T.atomic_or(self.state[2], counts[w, 2])
                    T.atomic_max(self.state[3], self.state[1] + 1)


class RunRecordingAlgo:


    def native(self, has_bodies=False, has_joints=False, *, summary=False):
        n, ni, bodies, joints, frames, pose_fields, cap, planes, fields = T.dynamic(
            "n ni bodies joints frames pose_fields cap planes fields"
        )
        self.run_state = T.Tensor((4,), "int32")
        if summary:
            from vertex_lab.contact.data import ContactHistoryData
            from vertex_lab.assembly.data import PlaneStateData

            self._aot_prune_unused = True
            self.integration = IntegrationData(
                integers=T.Tensor((1, ni), "int32")
            )
            self.history = ContactHistoryData.__new__(ContactHistoryData)
            self.history.ids = T.Tensor((1, 4, cap), "int32")
            self.history.weights = T.Tensor((1, 4, cap), "float32")
            self.history.state = T.Tensor((1, cap, 8), "float32")
            self.history.rows = T.Tensor((1, cap), "int32")
            self.history.control = T.Tensor((1, 4), "int32")
            self.plane = PlaneStateData(
                state=T.Tensor((planes, n, fields, 1), "float32"),
                active=T.Tensor((planes, n, 1), "int32"),
                table=T.Tensor((1, planes, 22), "float32"),
            )
            self.body_loads = T.Tensor((frames, bodies), "float32")
            self.body_forces = T.Tensor((frames, bodies, 3), "float32")
            self.body_contacts = T.Tensor((frames, bodies), "int32")
            self.plane_load = T.Tensor((frames, 1), "float32")
        else:
            self.integration = IntegrationData(
                positions=T.Tensor((1, n, 3), "float32")
            )
            self.positions = T.Tensor((frames, n, 3), "float32")
            if has_bodies:
                self.pose = T.Tensor((1, bodies, pose_fields), "float32")
                self.poses = T.Tensor((frames, bodies, pose_fields), "float32")
            if has_joints:
                from vertex_lab.model.joint import JointData

                self.joint = JointData.native_monitor(
                    1, joints, recording=True
                )
                self.controls = T.Tensor((frames, joints, 5), "float32")
                self.joint_states = T.Tensor((frames, joints, 3), "float32")
                self.joint_errors = T.Tensor((frames, joints, 12), "float32")

    @partialmethod
    @T.macro
    def record_row(self, source, target, frame, index):
        width = source.shape[2]
        if index < source.shape[1] * width:
            target[frame, index // width, index % width] = source[
                0, index // width, index % width
            ]

    @variants(
        (False, False),
        (True, False),
        (True, True),
        state=native,
        bind=True,
        selected=True,
    )
    def record(self, has_bodies, has_joints, initial: T.int32 = 0):
        positions = self.integration.positions
        n = positions.shape[1]
        frames = self.positions.shape[0]
        total = n * 3
        if has_bodies:
            pose = self.pose
            total = T.max(total, pose.shape[1] * pose.shape[2])
        if has_joints:
            joint = self.joint
            total = T.max(total, joint.error.shape[1] * 12)
        with T.Kernel(T.ceildiv(total, 128), threads=128) as block:
            for lane in T.Parallel(128):
                index = block * 128 + lane
                frame = self.run_state[1] + 1 - initial
                if frame < frames and self.run_state[2] == 0:
                    self.record_row(positions, self.positions, frame, index)
                    if has_bodies:
                        self.record_row(pose, self.poses, frame, index)
                    if has_joints:
                        self.record_row(joint.control, self.controls, frame, index)
                        self.record_row(joint.values, self.joint_states, frame, index)
                        self.record_row(joint.error, self.joint_errors, frame, index)

    @variants((), state=lambda owner: owner.native(summary=True), bind=True)
    def summary(self, initial: T.int32 = 0):
        I = self.integration.integers
        Ids = self.history.ids
        Weights = self.history.weights
        History = self.history.state
        Rows = self.history.rows
        Control = self.history.control
        PlaneValues = self.plane.state
        PlaneActive = self.plane.active
        PlaneTable = self.plane.table
        State = self.run_state
        BodyLoads = self.body_loads
        BodyForces = self.body_forces
        BodyContacts = self.body_contacts
        PlaneLoad = self.plane_load
        cap = History.shape[1]
        bodies, frames = BodyLoads.shape[1], BodyLoads.shape[0]
        plane_count = PlaneValues.shape[0]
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
            if body < bodies and State[2] == 0:
                for block in T.serial(T.ceildiv(T.min(Control[0, 1], cap), 128)):
                    for lane in T.Parallel(128):
                        row = block * 128 + lane
                        if row < T.min(Control[0, 1], cap):
                            slot = Rows[0, row]
                            soft = T.alloc_var("bool", init=False)
                            owned = T.alloc_var("bool", init=False)
                            nonzero = T.alloc_var("int32", init=0)
                            weight = T.alloc_var("float32", init=0)
                            for h in T.unroll(4):
                                vertex = Ids[0, h, slot]
                                if Weights[0, h, slot] != 0:
                                    nonzero += 1
                                if vertex >= 0:
                                    owner = I[0, I[0, Field.vertex_body] + vertex]
                                    soft = soft or owner < 0
                                    owned = owned or owner == body
                                    if owner == body:
                                        weight += Weights[0, h, slot]
                            if soft and owned and nonzero > 1:
                                value = T.alloc_var("float32", init=0)
                                for k in T.unroll(3):
                                    value += (
                                        History[0, slot, k] * History[0, slot, 4 + k]
                                    )
                                value = T.max(T.float32(0), value)
                                load[lane] += value
                                contacts[lane] += T.Cast("int32", value > 1e-6)
                                for k in T.unroll(3):
                                    force[k, lane] += (
                                        weight * value * History[0, slot, 4 + k]
                                    )
            elif body == bodies and State[2] == 0:
                for p in T.serial(plane_count):
                    for block in T.serial(
                        T.ceildiv(I[0, Field.soft_vertex_count], 128)
                    ):
                        for lane in T.Parallel(128):
                            vertex = block * 128 + lane
                            if vertex < I[0, Field.soft_vertex_count]:
                                if PlaneActive[p, vertex, 0] != 0:
                                    value = T.alloc_var("float32", init=0)
                                    for k in T.unroll(3):
                                        value += (
                                            PlaneValues[p, vertex, k, 0]
                                            * PlaneTable[0, p, k]
                                        )
                                    load[lane] += T.max(T.float32(0), value)
            frame = State[1] + 1 - initial
            T.reduce_sum(load, total, dim=0)
            T.reduce_sum(contacts, count, dim=0)
            if State[2] == 0 and frame < frames:
                for once in T.Parallel(1):
                    if body < bodies:
                        BodyLoads[frame, body] = total[0]
                        BodyContacts[frame, body] = count[0]
                    else:
                        PlaneLoad[frame, 0] = total[0]
            T.reduce_sum(force, total_force, dim=1)
            for k in T.unroll(3):
                if State[2] == 0 and frame < frames:
                    for once in T.Parallel(1):
                        if body < bodies:
                            BodyForces[frame, body, k] = total_force[k]


globals().update(export_methods(DeviceRunAlgo, RunRecordingAlgo))
