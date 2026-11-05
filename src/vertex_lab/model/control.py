"""Joint keyframe inputs and bindings for device-owned control."""

from __future__ import annotations

from functools import partialmethod
from itertools import product

import tilelang.language as T
from tvm.tirx import Var

from vertex_lab.aot.declarations import export_methods, variants
from vertex_lab.common.views import local_arrays
from vertex_lab.model.body_math import (
    inverse_frame,
    quaternion_matrix,
    quaternion_multiply,
)


worlds, joints, bodies, keys, movable = T.dynamic("worlds joints bodies keys movable")










class JointControlAlgo:


    _aot_prune_unused = True

    def configure_descendants(self):
        self.joint_ids = T.Tensor((joints, 3), "int32")
        self.scratch = T.Tensor((joints, bodies), "int32")
        self.descendants = T.Tensor((joints, bodies + 1), "int32")

    @variants((), state=lambda owner: owner.configure_descendants(), bind=True)
    def build_descendants(self):
        with T.Kernel(joints, threads=32) as joint:
            for lane in T.Parallel(1):
                self.scratch[joint, 0] = self.joint_ids[joint, 1]
                pending = T.alloc_var("int32", init=1)
                visited = T.alloc_var("int32", init=0)
                valid = T.alloc_var("bool", init=True)
                while pending > 0 and visited < bodies and valid:
                    pending -= 1
                    body = T.alloc_var("int32", init=self.scratch[joint, pending])
                    self.descendants[joint, visited] = body
                    visited += 1
                    for child in T.serial(joints):
                        if self.joint_ids[child, 0] == body:
                            if pending < bodies:
                                self.scratch[joint, pending] = self.joint_ids[child, 1]
                                pending += 1
                            else:
                                valid = False
                self.descendants[joint, bodies] = T.if_then_else(
                    valid and pending == 0, visited, -1
                )

    def _configure(
        self, gravity_compensation, sampled=False, update_velocity=True, body_dofs=6
    ):
        dtype = "float32"
        self.committed = T.Tensor(
            (worlds, bodies, 12 if body_dofs == 12 else 7), "float32"
        )
        self.joint_ids = T.Tensor((joints, 3), "int32")
        self.joint_frames = T.Tensor((worlds, joints, 2, 7), "float32")
        self.joint_control = T.Tensor((worlds, joints, 5), "float32")
        self.status = T.Tensor((worlds, 3), "int32")
        self.clock = T.Tensor((4,), "int32")
        if not sampled:
            self.keys = T.Tensor((keys,), dtype)
        self.targets = T.Tensor((keys, joints), dtype)
        if gravity_compensation:
            self.descendants = T.Tensor((joints, bodies + 1), "int32")
            self.masses = T.Tensor((worlds, bodies), dtype)
            self.gravity = T.Tensor((worlds, 3), dtype)
        self.dt = Var("dt", dtype)

    @partialmethod
    @T.macro
    def position(self, joint, time, result):
        dtype = result.dtype
        scalar = T.float32
        result[0] = self.targets[self.keys.shape[0] - 1, joint]
        found = T.alloc_var("bool", init=False)
        for key in T.serial(self.keys.shape[0] - 1):
            if not found and time <= self.keys[key + 1]:
                duration = self.keys[key + 1] - self.keys[key]
                a = T.alloc_var(
                    dtype,
                    init=T.min(
                        scalar(1),
                        T.max(scalar(0), (time - self.keys[key]) / duration),
                    ),
                )
                a = a * a * (3 - 2 * a)
                result[0] = (1 - a) * self.targets[key, joint] + a * self.targets[
                    key + 1, joint
                ]
                found = True

    @variants(
        *product((False, True), repeat=3),
        *((*choices, 12) for choices in product((False, True), repeat=3)),
        bind=True,
    )
    def joint_drive(
        self, gravity_compensation, sampled=False, update_velocity=True, body_dofs=6
    ):
        affine = body_dofs == 12
        dtype = "float32"
        scalar = T.float32
        with T.Kernel(joints, worlds, threads=32) as (joint, w):
            for lane in T.Parallel(1):
                valid = T.alloc_var("bool", init=True)
                if sampled:
                    valid = self.clock[1] + 1 < keys
                else:
                    for key in T.serial(keys):
                        if not T.isfinite(self.keys[key]) or not T.isfinite(
                            self.targets[key, joint]
                        ):
                            valid = False
                        if key > 0:
                            if self.keys[key] <= self.keys[key - 1]:
                                valid = False
                if gravity_compensation:
                    if self.descendants[joint, bodies] < 0:
                        valid = False
                if not valid:
                    T.atomic_or(self.status[w, 2], 2)
                else:
                    time = scalar(self.clock[1] + 1) * self.dt
                    previous = scalar(self.clock[1]) * self.dt
                    target, old_target = local_arrays(2, (1,), "float32")
                    if sampled:
                        target[0] = self.targets[self.clock[1] + 1, joint]
                        old_target[0] = self.targets[self.clock[1], joint]
                    else:
                        self.position(joint, time, target)
                        self.position(joint, previous, old_target)
                    (self.joint_control)[w, joint, 0] = T.float32(target[0])
                    if update_velocity:
                        (self.joint_control)[w, joint, 1] = T.float32(
                            (target[0] - old_target[0]) / self.dt
                        )
                    if gravity_compensation:
                        q = T.alloc_local((4,), "float32")
                        R, U = local_arrays(2, (3, 3), "float32")
                        parent = (self.joint_ids)[joint, 0]
                        if affine:
                            for i in T.unroll(3):
                                for j in T.unroll(3):
                                    R[i, j] = T.if_then_else(
                                        parent >= 0,
                                        self.committed[
                                            w, T.max(parent, 0), 3 + 3 * j + i
                                        ],
                                        T.float32(i == j),
                                    )
                        else:
                            for k in T.unroll(4):
                                q[k] = T.if_then_else(
                                    parent >= 0,
                                    scalar(self.committed[w, T.max(parent, 0), 3 + k]),
                                    scalar(k == 0),
                                )
                            quaternion_matrix(q, R)
                        for k in T.unroll(4):
                            q[k] = scalar((self.joint_frames)[w, joint, 0, 3 + k])
                        quaternion_matrix(q, U)
                        axis, origin, force, torque = local_arrays(4, (3,), "float32")
                        for k in T.unroll(3):
                            axis[k] = 0
                            origin[k] = T.if_then_else(
                                parent >= 0,
                                scalar(self.committed[w, T.max(parent, 0), k]),
                                scalar(0),
                            )
                            force[k], torque[k] = 0, 0
                            for a in T.unroll(3):
                                axis[k] += R[k, a] * U[a, 2]
                                origin[k] += R[k, a] * scalar(
                                    (self.joint_frames)[w, joint, 0, a]
                                )
                        if affine:
                            affine_work = T.alloc_var("float32", init=0.0)
                            frame, inverse = local_arrays(2, (3, 3))
                            frame_valid = T.alloc_local((1,), "int32")
                            for i in T.unroll(3):
                                for j in T.unroll(3):
                                    frame[i, j] = 0.0
                                    for k in T.unroll(3):
                                        frame[i, j] += R[i, k] * U[k, j]
                            inverse_frame(frame, inverse, frame_valid)
                            if frame_valid[0] == 0:
                                T.atomic_or(self.status[w, 2], 32)
                        for row in T.serial(self.descendants[joint, bodies]):
                            body = self.descendants[joint, row]
                            f, r = local_arrays(2, (3,), "float32")
                            for k in T.unroll(3):
                                f[k] = self.masses[w, body] * self.gravity[w, k]
                                r[k] = scalar(self.committed[w, body, k]) - origin[k]
                                force[k] += f[k]
                            for k in T.unroll(3):
                                torque[k] += (
                                    r[(k + 1) % 3] * f[(k + 2) % 3]
                                    - r[(k + 2) % 3] * f[(k + 1) % 3]
                                )
                            if affine:
                                material = T.alloc_local((3,), "float32")
                                for i in T.unroll(3):
                                    material[i] = 0.0
                                    for k in T.unroll(3):
                                        material[i] += inverse[i, k] * r[k]
                                for i in T.unroll(3):
                                    speed = T.if_then_else(
                                        (self.joint_ids)[joint, 2] == 2,
                                        frame[i, 2],
                                        frame[i, 1] * material[0]
                                        - frame[i, 0] * material[1],
                                    )
                                    affine_work -= f[i] * speed
                        effort = T.alloc_var(dtype, init=0)
                        for k in T.unroll(3):
                            effort -= axis[k] * (
                                force[k]
                                if (self.joint_ids)[joint, 2] == 2
                                else torque[k]
                            )
                        (self.joint_control)[w, joint, 2] = (
                            affine_work if affine else T.float32(effort)
                        )


class KinematicControlAlgo:
    _aot_prune_unused = True

    def _configure(self):
        self.target = T.Tensor((worlds, bodies, 7), "float32")
        self.joint_ids = T.Tensor((joints, 3), "int32")
        self.joint_frames = T.Tensor((worlds, joints, 2, 7), "float32")
        self.joint_control = T.Tensor((worlds, joints, 5), "float32")
        self.status = T.Tensor((worlds, 3), "int32")
        self.targets = T.Tensor((keys, movable), "float32")
        self.steps_per_key = Var("steps_per_key", "int32")
        self.clock = T.Tensor((4,), "int32")
        self.dt = Var("dt", "float32")

    @variants((), bind=True)
    def kinematic_drive(self):
        with T.Kernel(worlds, threads=32) as w:
            if T.get_thread_binding() == 0:
                key = self.clock[1] // self.steps_per_key
                alpha = (
                    T.float32(self.clock[1] % self.steps_per_key + 1)
                    / self.steps_per_key
                )
                if key + 1 >= keys:
                    T.atomic_or(self.status[w, 2], 2)
                else:
                    column = T.alloc_var("int32", init=0)
                    parent_q, frame_q, turn, inverse, child_q, temporary = local_arrays(
                        6, (4,), "float32"
                    )
                    parent_r, frame_r, child_r = local_arrays(3, (3, 3), "float32")
                    for joint in T.serial(joints):
                        parent, child, kind = (
                            (self.joint_ids)[joint, 0],
                            (self.joint_ids)[joint, 1],
                            (self.joint_ids)[joint, 2],
                        )
                        angle = T.alloc_var("float32", init=0)
                        if kind != 0:
                            old, following = (
                                self.targets[key, column],
                                self.targets[key + 1, column],
                            )
                            angle = old + alpha * (following - old)
                            (self.joint_control)[w, joint, 0] = T.float32(angle)
                            (self.joint_control)[w, joint, 1] = T.float32(
                                (following - old)
                                / (self.steps_per_key * self.dt)
                            )
                            column += 1
                        for k in T.unroll(4):
                            parent_q[k] = T.float32(self.target[w, parent, 3 + k])
                            temporary[k] = T.float32(
                                (self.joint_frames)[w, joint, 0, 3 + k]
                            )
                            inverse[k] = T.float32(
                                (self.joint_frames)[w, joint, 1, 3 + k]
                            ) * T.if_then_else(k == 0, 1, -1)
                            turn[k] = T.float32(k == 0)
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
                            self.target[w, child, 3 + k] = T.float32(child_q[k])
                        quaternion_matrix(child_q, child_r)
                        for k in T.unroll(3):
                            value = T.alloc_var(
                                "float32",
                                init=T.float32(self.target[w, parent, k]),
                            )
                            for axis in T.unroll(3):
                                value += parent_r[k, axis] * T.float32(
                                    (self.joint_frames)[w, joint, 0, axis]
                                ) - child_r[k, axis] * T.float32(
                                    (self.joint_frames)[w, joint, 1, axis]
                                )
                            if kind == 2:
                                value += frame_r[k, 2] * angle
                            self.target[w, child, k] = T.float32(value)


globals().update(export_methods(JointControlAlgo, KinematicControlAlgo))
