"""Rigid joint control operators."""

from __future__ import annotations

from cutlass.cute import Boolean, Float32, Int32, Int64, Pointer
from kCuteDSL.aot import AotSpec, SymbolicTensorSpec, SymDim, aot_kernel, variants
from kCuteDSL.core import CuteKernel, GMemRead, GMemReadWrite, GMemWrite, LaunchConfig
from kCuteDSL.dsl import cute, cutlass
from kCuteDSL.types import F32, I32, CuteStreamLike, CuteTensorLike

from enjade.backend.device.spec import Addressable
from enjade.backend.views.common import local_arrays
from enjade.core.layout.body_math.common import pose_matrix, quaternion_matrix
from enjade.domains.rigid.control.common import joint_drive, joint_transform
from enjade.domains.rigid.control.components import ControlStatus
from enjade.domains.rigid.control.spec import (
    ControlSpec,
    JointDriveSpec,
    RecordedDriveIoSpec,
)


@aot_kernel("model_control_build_descendants")
class BuildDescendantsKernel(CuteKernel[ControlSpec]):
    @classmethod
    def default_spec(cls) -> ControlSpec:
        return ControlSpec(1)

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="build_descendants",
            tensors=(
                SymbolicTensorSpec(
                    "joint_ids",
                    "int32",
                    (
                        SymDim("joint_ids0"),
                        SymDim("joint_ids1"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "scratch",
                    "int32",
                    (
                        SymDim("scratch0"),
                        SymDim("scratch1"),
                    ),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "descendants",
                    "int32",
                    (
                        SymDim("descendants0"),
                        SymDim("descendants1"),
                    ),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
            ),
            enable_tvm_ffi=False,
        )

    def launch_config(self, n: int) -> LaunchConfig:
        assert n > 0
        return LaunchConfig(grid=((n + 0) // 1, 1, 1), block=(1, 1, 1))

    @cute.jit
    def launch(
        self,
        joint_ids: CuteTensorLike,
        scratch: CuteTensorLike,
        descendants: CuteTensorLike,
        stream: CuteStreamLike,
    ) -> None:
        n = cute.size(joint_ids, mode=[0])
        if n > 0:
            joint_ids_view: GMemRead[I32] = GMemRead(joint_ids, alignment_bytes=4)
            scratch_view: GMemReadWrite[I32] = GMemReadWrite(scratch, alignment_bytes=4)
            descendants_view: GMemWrite[I32] = GMemWrite(descendants, alignment_bytes=4)
            self.kernel(
                joint_ids_view,
                scratch_view,
                descendants_view,
                cute.size(scratch, mode=[1]),
                cute.size(joint_ids, mode=[0]),
            ).launch(grid=(n, 1, 1), block=(1, 1, 1), stream=stream)

    @cute.kernel
    def kernel(
        self,
        joint_ids: GMemRead[I32],
        scratch: GMemReadWrite[I32],
        descendants: GMemWrite[I32],
        scratch_extent1: Int32,
        joint_ids_extent0: Int32,
    ) -> None:
        joint = cute.arch.block_idx()[0]
        bodies = scratch_extent1
        joints = joint_ids_extent0
        for _ in cutlass.range(cute.arch.thread_idx()[0], 1, cute.arch.block_dim()[0]):
            scratch.store(joint_ids.load((joint, 1)), (joint, 0))
            pending = cutlass.Int32(1)
            visited = cutlass.Int32(0)
            valid = cutlass.Boolean(True)
            while pending > 0 and visited < bodies and valid:
                pending -= 1
                body = cutlass.Int32(scratch.load((joint, pending)))
                descendants.store(body, (joint, visited))
                visited += 1
                for child in cutlass.range(joints):
                    if joint_ids.load((child, 0)) == body:
                        if pending < bodies:
                            scratch.store(joint_ids.load((child, 1)), (joint, pending))
                            pending += 1
                        else:
                            valid = False
            descendants.store(
                visited if valid and pending == 0 else -1, (joint, bodies)
            )


@aot_kernel("model_control_joint_preload")
class JointPreloadKernel(CuteKernel[ControlSpec]):
    @classmethod
    def default_spec(cls) -> ControlSpec:
        return ControlSpec(32)

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="joint_preload",
            tensors=(
                SymbolicTensorSpec(
                    "control",
                    "float32",
                    (
                        SymDim("control0"),
                        SymDim("control1"),
                        SymDim("control2"),
                    ),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "joints",
                    "int32",
                    (SymDim("joints0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "ramps",
                    "float32",
                    (
                        SymDim("ramps0"),
                        SymDim("ramps1"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
            ),
            enable_tvm_ffi=False,
        )

    def launch_config(self, n: int) -> LaunchConfig:
        assert n > 0
        return LaunchConfig(grid=((n + 31) // 32, 1, 1), block=(32, 1, 1))

    @cute.jit
    def launch(
        self,
        control: CuteTensorLike,
        joints: CuteTensorLike,
        ramps: CuteTensorLike,
        shared_opening: Boolean,
        stream: CuteStreamLike,
    ) -> None:
        n = cute.size(joints, mode=[0])
        if n > 0:
            control_view: GMemReadWrite[F32] = GMemReadWrite(control, alignment_bytes=4)
            joints_view: GMemRead[I32] = GMemRead(joints, alignment_bytes=4)
            ramps_view: GMemRead[F32] = GMemRead(ramps, alignment_bytes=4)
            self.kernel(
                control_view,
                joints_view,
                ramps_view,
                cutlass.Boolean(shared_opening),
                cute.size(joints, mode=[0]),
            ).launch(
                grid=(cute.ceil_div(n, 32), cute.size(control, mode=[0]), 1),
                block=(32, 1, 1),
                stream=stream,
            )

    @cute.kernel
    def kernel(
        self,
        control: GMemReadWrite[F32],
        joints: GMemRead[I32],
        ramps: GMemRead[F32],
        shared_opening: Boolean,
        joints_extent0: Int32,
    ) -> None:
        i = cute.arch.block_idx()[0] * 32 + cute.arch.thread_idx()[0]
        world = cute.arch.block_idx()[1]
        if i < joints_extent0:
            j = joints.load(i)
            start, end, effort = (
                ramps.load((i, 0)),
                ramps.load((i, 1)),
                ramps.load((i, 2)),
            )
            opening = control.load((world, j, 0))
            if shared_opening:
                for other in cutlass.range(joints_extent0):
                    opening = max(opening, control.load((world, joints.load(other), 0)))
            fraction = (opening - start) / (end - start)
            control.store(
                control.load((world, j, 2)) + effort * min(1.0, max(0.0, fraction)),
                (world, j, 2),
            )


@aot_kernel("model_control_reset_surface")
class ResetSurfaceKernel(CuteKernel[ControlSpec]):
    @classmethod
    def default_spec(cls) -> ControlSpec:
        return ControlSpec(128)

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="reset_surface",
            tensors=(
                SymbolicTensorSpec(
                    "target",
                    "float32",
                    (
                        SymDim("target0"),
                        SymDim("target1"),
                        SymDim("target2"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "velocity",
                    "float32",
                    (
                        SymDim("velocity0"),
                        SymDim("velocity1"),
                        SymDim("velocity2"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "rdot",
                    "float32",
                    (
                        SymDim("rdot0"),
                        SymDim("rdot1"),
                        SymDim("rdot2"),
                        SymDim("rdot3"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "points",
                    "float32",
                    (
                        SymDim("points0"),
                        SymDim("points1"),
                        SymDim("points2"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "owners",
                    "int32",
                    (SymDim("owners0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "positions",
                    "float32",
                    (
                        SymDim("positions0"),
                        SymDim("positions1"),
                        SymDim("positions2"),
                    ),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "speeds",
                    "float32",
                    (
                        SymDim("speeds0"),
                        SymDim("speeds1"),
                        SymDim("speeds2"),
                    ),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
            ),
            enable_tvm_ffi=False,
        )

    def launch_config(self, n: int) -> LaunchConfig:
        assert n > 0
        return LaunchConfig(grid=((n + 127) // 128, 1, 1), block=(128, 1, 1))

    @cute.jit
    def launch(
        self,
        target: CuteTensorLike,
        velocity: CuteTensorLike,
        rdot: CuteTensorLike,
        points: CuteTensorLike,
        owners: CuteTensorLike,
        positions: CuteTensorLike,
        speeds: CuteTensorLike,
        stream: CuteStreamLike,
    ) -> None:
        n = cute.size(positions, mode=[1])
        worlds = cute.size(positions, mode=[0])
        if n > 0 and worlds > 0:
            target_view: GMemRead[F32] = GMemRead(target, alignment_bytes=4)
            velocity_view: GMemRead[F32] = GMemRead(velocity, alignment_bytes=4)
            rdot_view: GMemRead[F32] = GMemRead(rdot, alignment_bytes=4)
            points_view: GMemRead[F32] = GMemRead(points, alignment_bytes=4)
            owners_view: GMemRead[I32] = GMemRead(owners, alignment_bytes=4)
            positions_view: GMemWrite[F32] = GMemWrite(positions, alignment_bytes=4)
            speeds_view: GMemWrite[F32] = GMemWrite(speeds, alignment_bytes=4)
            self.kernel(
                target_view,
                velocity_view,
                rdot_view,
                points_view,
                owners_view,
                positions_view,
                speeds_view,
                cute.size(positions, mode=[1]),
                cute.size(target, mode=[2]),
            ).launch(
                grid=(cute.ceil_div(n, 128), worlds, 1),
                block=(128, 1, 1),
                stream=stream,
            )

    @cute.kernel
    def kernel(
        self,
        target: GMemRead[F32],
        velocity: GMemRead[F32],
        rdot: GMemRead[F32],
        points: GMemRead[F32],
        owners: GMemRead[I32],
        positions: GMemWrite[F32],
        speeds: GMemWrite[F32],
        positions_extent1: Int32,
        target_extent2: Int32,
    ) -> None:
        w = cute.arch.block_idx()[1]
        p = cute.arch.block_idx()[0] * 128 + cute.arch.thread_idx()[0]
        if p < positions_extent1:
            body = owners.load(p)
            (rotation,) = local_arrays(1, (3, 3))
            pose_matrix(target, w, body, rotation, target_extent2)
            for i in cutlass.range_constexpr(3):
                x, v = (target.load((w, body, i)), velocity.load((w, body, i)))
                for a in cutlass.range_constexpr(3):
                    x += rotation[i, a] * points.load((p, a, w))
                    v += rdot.load((w, body, i, a)) * points.load((p, a, w))
                positions.store(x, (w, p, i))
                speeds.store(v, (w, p, i))


@aot_kernel("model_control_reset_joints")
class ResetJointsKernel(CuteKernel[ControlSpec]):
    @classmethod
    def default_spec(cls) -> ControlSpec:
        return ControlSpec(1)

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="reset_joints",
            tensors=(
                SymbolicTensorSpec(
                    "target",
                    "float32",
                    (
                        SymDim("target0"),
                        SymDim("target1"),
                        SymDim("target2"),
                    ),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "joint_ids",
                    "int32",
                    (
                        SymDim("joint_ids0"),
                        SymDim("joint_ids1"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "joint_frames",
                    "float32",
                    (
                        SymDim("joint_frames0"),
                        SymDim("joint_frames1"),
                        SymDim("joint_frames2"),
                        SymDim("joint_frames3"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "order",
                    "int32",
                    (SymDim("order0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "qpos",
                    "float32",
                    (
                        SymDim("qpos0"),
                        SymDim("qpos1"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "qvel",
                    "float32",
                    (
                        SymDim("qvel0"),
                        SymDim("qvel1"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "velocity",
                    "float32",
                    (
                        SymDim("velocity0"),
                        SymDim("velocity1"),
                        SymDim("velocity2"),
                    ),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "angular",
                    "float32",
                    (
                        SymDim("angular0"),
                        SymDim("angular1"),
                        SymDim("angular2"),
                    ),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "rdot",
                    "float32",
                    (
                        SymDim("rdot0"),
                        SymDim("rdot1"),
                        SymDim("rdot2"),
                        SymDim("rdot3"),
                    ),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
            ),
            enable_tvm_ffi=False,
        )

    def launch_config(self, n: int) -> LaunchConfig:
        assert n > 0
        return LaunchConfig(grid=(n, 1, 1), block=(1, 1, 1))

    @cute.jit
    def launch(
        self,
        target: CuteTensorLike,
        joint_ids: CuteTensorLike,
        joint_frames: CuteTensorLike,
        order: CuteTensorLike,
        qpos: CuteTensorLike,
        qvel: CuteTensorLike,
        velocity: CuteTensorLike,
        angular: CuteTensorLike,
        rdot: CuteTensorLike,
        stream: CuteStreamLike,
    ) -> None:
        n = cute.size(target, mode=[0])
        if n > 0:
            target_view: GMemReadWrite[F32] = GMemReadWrite(target, alignment_bytes=4)
            joint_ids_view: GMemRead[I32] = GMemRead(joint_ids, alignment_bytes=4)
            joint_frames_view: GMemRead[F32] = GMemRead(joint_frames, alignment_bytes=4)
            order_view: GMemRead[I32] = GMemRead(order, alignment_bytes=4)
            qpos_view: GMemRead[F32] = GMemRead(qpos, alignment_bytes=4)
            qvel_view: GMemRead[F32] = GMemRead(qvel, alignment_bytes=4)
            velocity_view: GMemReadWrite[F32] = GMemReadWrite(
                velocity, alignment_bytes=4
            )
            angular_view: GMemReadWrite[F32] = GMemReadWrite(angular, alignment_bytes=4)
            rdot_view: GMemWrite[F32] = GMemWrite(rdot, alignment_bytes=4)
            self.kernel(
                target_view,
                joint_ids_view,
                joint_frames_view,
                order_view,
                qpos_view,
                qvel_view,
                velocity_view,
                angular_view,
                rdot_view,
                cute.size(order, mode=[0]),
                cute.size(target, mode=[1]),
                cute.size(target, mode=[2]),
            ).launch(grid=(n, 1, 1), block=(1, 1, 1), stream=stream)

    @cute.kernel
    def kernel(
        self,
        target: GMemReadWrite[F32],
        joint_ids: GMemRead[I32],
        joint_frames: GMemRead[F32],
        order: GMemRead[I32],
        qpos: GMemRead[F32],
        qvel: GMemRead[F32],
        velocity: GMemReadWrite[F32],
        angular: GMemReadWrite[F32],
        rdot: GMemWrite[F32],
        order_extent0: Int32,
        target_extent1: Int32,
        target_extent2: Int32,
    ) -> None:
        w = cute.arch.block_idx()[0]
        parent_r, frame_r, child_r = local_arrays(3, (3, 3))
        for index in cutlass.range(order_extent0):
            joint = order.load(index)
            parent, child, kind = (
                joint_ids.load((joint, 0)),
                joint_ids.load((joint, 1)),
                joint_ids.load((joint, 2)),
            )
            angle, speed = (qpos.load((w, joint)), qvel.load((w, joint)))
            joint_transform(
                target,
                joint_frames,
                w,
                joint,
                parent,
                child,
                kind,
                angle,
                parent_r,
                frame_r,
                child_r,
                target_extent2,
            )
            for i in cutlass.range_constexpr(3):
                angular.store(0.0, (w, child, i))
                velocity.store(0.0, (w, child, i))
                if parent >= 0:
                    angular.store(angular.load((w, parent, i)), (w, child, i))
                    velocity.store(velocity.load((w, parent, i)), (w, child, i))
                if kind == 1:
                    angular.store(
                        angular.load((w, child, i)) + frame_r[i, 2] * speed,
                        (w, child, i),
                    )
                if kind == 2:
                    velocity.store(
                        velocity.load((w, child, i)) + frame_r[i, 2] * speed,
                        (w, child, i),
                    )
            for i in cutlass.range_constexpr(3):
                j, k = ((i + 1) % 3, (i + 2) % 3)
                if parent >= 0:
                    velocity.store(
                        velocity.load((w, child, i))
                        + (
                            angular.load((w, parent, j))
                            * (target.load((w, child, k)) - target.load((w, parent, k)))
                            - angular.load((w, parent, k))
                            * (target.load((w, child, j)) - target.load((w, parent, j)))
                        ),
                        (w, child, i),
                    )
                if kind == 1:
                    for a in cutlass.range_constexpr(3):
                        velocity.store(
                            velocity.load((w, child, i))
                            - speed
                            * joint_frames.load((w, joint, 1, a))
                            * (
                                frame_r[j, 2] * child_r[k, a]
                                - frame_r[k, 2] * child_r[j, a]
                            ),
                            (w, child, i),
                        )
        for body in cutlass.range(target_extent1):
            if target_extent2 == 12:
                for i in cutlass.range_constexpr(3):
                    for j in cutlass.range_constexpr(3):
                        child_r[i, j] = target.load((w, body, 3 + 3 * j + i))
            else:
                q = cute.make_rmem_tensor(cute.make_layout((4,)), cutlass.Float32)
                for i in cutlass.range_constexpr(4):
                    q[i] = target.load((w, body, 3 + i))
                quaternion_matrix(q, child_r)
            for i in cutlass.range_constexpr(3):
                j, k = ((i + 1) % 3, (i + 2) % 3)
                for a in cutlass.range_constexpr(3):
                    rdot.store(
                        angular.load((w, body, j)) * child_r[k, a]
                        - angular.load((w, body, k)) * child_r[j, a],
                        (w, body, i, a),
                    )


@aot_kernel("model_control_kinematic_drive")
class KinematicDriveKernel(CuteKernel[ControlSpec]):
    @classmethod
    def default_spec(cls) -> ControlSpec:
        return ControlSpec(1)

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="kinematic_drive",
            tensors=(
                SymbolicTensorSpec(
                    "target",
                    "float32",
                    (
                        SymDim("target0"),
                        SymDim("target1"),
                        SymDim("target2"),
                    ),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "joint_ids",
                    "int32",
                    (
                        SymDim("joint_ids0"),
                        SymDim("joint_ids1"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "joint_frames",
                    "float32",
                    (
                        SymDim("joint_frames0"),
                        SymDim("joint_frames1"),
                        SymDim("joint_frames2"),
                        SymDim("joint_frames3"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "joint_control",
                    "float32",
                    (
                        SymDim("joint_control0"),
                        SymDim("joint_control1"),
                        SymDim("joint_control2"),
                    ),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec("targets", "pointer", (), 4, "read"),
                SymbolicTensorSpec("clock", "pointer", (), 4, "read"),
                SymbolicTensorSpec(
                    "status",
                    "int32",
                    (SymDim("status0"), SymDim("status1")),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
            ),
            enable_tvm_ffi=False,
        )

    def launch_config(self, n: int) -> LaunchConfig:
        assert n > 0
        return LaunchConfig(grid=(n, 1, 1), block=(1, 1, 1))

    @cute.jit
    def launch(
        self,
        target: CuteTensorLike,
        joint_ids: CuteTensorLike,
        joint_frames: CuteTensorLike,
        joint_control: CuteTensorLike,
        targets: Pointer,
        targets_d0: Int32,
        targets_d1: Int32,
        targets_s0: Int64,
        targets_s1: Int64,
        clock: Pointer,
        clock_d0: Int32,
        clock_s0: Int64,
        dt: Float32,
        steps_per_key: Int32,
        status: Addressable,
        stream: CuteStreamLike,
    ) -> None:
        n = cute.size(target, mode=[0])
        if n > 0:
            target_view: GMemReadWrite[F32] = GMemReadWrite(target, alignment_bytes=4)
            joint_ids_view: GMemRead[I32] = GMemRead(joint_ids, alignment_bytes=4)
            joint_frames_view: GMemRead[F32] = GMemRead(joint_frames, alignment_bytes=4)
            joint_control_view: GMemWrite[F32] = GMemWrite(
                joint_control, alignment_bytes=4
            )
            targets_view: GMemRead[F32] = GMemRead(
                cute.make_tensor(
                    cute.recast_ptr(targets, dtype=cutlass.Float32),
                    cute.make_layout(
                        (targets_d0, targets_d1), stride=(targets_s0, targets_s1)
                    ),
                ),
                alignment_bytes=4,
            )
            clock_view: GMemRead[I32] = GMemRead(
                cute.make_tensor(
                    cute.recast_ptr(clock, dtype=cutlass.Int32),
                    cute.make_layout((clock_d0,), stride=(clock_s0,)),
                ),
                alignment_bytes=4,
            )
            status_view: GMemWrite[I32] = GMemWrite(
                ControlStatus(
                    self.spec,
                    status.iterator,
                    cute.get(status.stride, mode=[0]),
                    cutlass.Int64(cute.get(status.stride, mode=[1])),
                ),
                alignment_bytes=4,
            )
            self.kernel(
                target_view,
                joint_ids_view,
                joint_frames_view,
                joint_control_view,
                status_view,
                targets_view,
                clock_view,
                dt,
                steps_per_key,
                targets_d0,
                cute.size(joint_ids, mode=[0]),
                cute.size(target, mode=[2]),
            ).launch(grid=(n, 1, 1), block=(1, 1, 1), stream=stream)

    @cute.kernel
    def kernel(
        self,
        target: GMemReadWrite[F32],
        joint_ids: GMemRead[I32],
        joint_frames: GMemRead[F32],
        joint_control: GMemWrite[F32],
        status: GMemWrite[I32],
        targets: GMemRead[F32],
        clock: GMemRead[I32],
        dt: Float32,
        steps_per_key: Int32,
        targets_extent0: Int32,
        joint_ids_extent0: Int32,
        target_extent2: Int32,
    ) -> None:
        w = cute.arch.block_idx()[0]
        keys = targets_extent0
        if cute.arch.thread_idx()[0] == 0:
            key = cutlass.Int32(clock.load(1)) // steps_per_key
            alpha = (
                cutlass.Float32(cutlass.Int32(clock.load(1)) % steps_per_key + 1)
                / steps_per_key
            )
            if key + 1 >= keys:
                status.store(cutlass.Int32(2), w)
            else:
                column = cutlass.Int32(0)
                parent_r, frame_r, child_r = local_arrays(3, (3, 3), cutlass.Float32)
                for joint in cutlass.range(joint_ids_extent0):
                    parent, child, kind = (
                        cutlass.Int32(joint_ids.load((joint, 0))),
                        cutlass.Int32(joint_ids.load((joint, 1))),
                        cutlass.Int32(joint_ids.load((joint, 2))),
                    )
                    angle = cutlass.Float32(0)
                    if kind != 0:
                        old, following = (
                            cutlass.Float32(targets.load((key, column))),
                            cutlass.Float32(targets.load((key + 1, column))),
                        )
                        angle = old + alpha * (following - old)
                        joint_control.store(cutlass.Float32(angle), (w, joint, 0))
                        joint_control.store(
                            cutlass.Float32((following - old) / (steps_per_key * dt)),
                            (w, joint, 1),
                        )
                        column += 1
                    joint_transform(
                        target,
                        joint_frames,
                        w,
                        joint,
                        parent,
                        child,
                        kind,
                        angle,
                        parent_r,
                        frame_r,
                        child_r,
                        target_extent2,
                    )


@aot_kernel("model_control_joint_drive")
@variants(
    JointDriveSpec(False, False, 6),
    JointDriveSpec(False, True, 6),
    JointDriveSpec(True, False, 6),
    JointDriveSpec(True, True, 6),
    JointDriveSpec(True, False, 12),
    JointDriveSpec(True, True, 12),
)
class JointDriveKernel(CuteKernel[JointDriveSpec]):
    @classmethod
    def default_spec(cls) -> JointDriveSpec:
        return JointDriveSpec(False, False, 6)

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="joint_drive",
            tensors=(
                SymbolicTensorSpec(
                    "committed",
                    "float32",
                    (
                        SymDim("committed0"),
                        SymDim("committed1"),
                        SymDim("committed2"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "joint_ids",
                    "int32",
                    (
                        SymDim("joint_ids0"),
                        SymDim("joint_ids1"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "joint_frames",
                    "float32",
                    (
                        SymDim("joint_frames0"),
                        SymDim("joint_frames1"),
                        SymDim("joint_frames2"),
                        SymDim("joint_frames3"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "joint_control",
                    "float32",
                    (
                        SymDim("joint_control0"),
                        SymDim("joint_control1"),
                        SymDim("joint_control2"),
                    ),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "keys",
                    "float32",
                    (
                        SymDim("keys0"),
                        SymDim("keys1"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                    optional=True,
                    enabled=not self.spec.sampled,
                ),
                SymbolicTensorSpec(
                    "descendants",
                    "int32",
                    (
                        SymDim("descendants0"),
                        SymDim("descendants1"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                    optional=True,
                    enabled=self.spec.gravity_compensation,
                ),
                SymbolicTensorSpec(
                    "masses",
                    "float32",
                    (
                        SymDim("masses0"),
                        SymDim("masses1"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                    optional=True,
                    enabled=self.spec.gravity_compensation,
                ),
                SymbolicTensorSpec(
                    "gravity",
                    "float32",
                    (
                        SymDim("gravity0"),
                        SymDim("gravity1"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                    optional=True,
                    enabled=self.spec.gravity_compensation,
                ),
                SymbolicTensorSpec("clock", "pointer", (), 4, "read"),
                SymbolicTensorSpec("targets", "pointer", (), 4, "read"),
                SymbolicTensorSpec(
                    "status",
                    "int32",
                    (
                        SymDim("status0"),
                        SymDim("status1"),
                    ),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
            ),
            enable_tvm_ffi=False,
        )

    def launch_config(self, n: int) -> LaunchConfig:
        assert n > 0
        return LaunchConfig(grid=(n, 1, 1), block=(1, 1, 1))

    @cute.jit
    def launch(
        self,
        committed: CuteTensorLike,
        joint_ids: CuteTensorLike,
        joint_frames: CuteTensorLike,
        joint_control: CuteTensorLike,
        keys: CuteTensorLike | None,
        descendants: CuteTensorLike | None,
        masses: CuteTensorLike | None,
        gravity: CuteTensorLike | None,
        clock: Pointer,
        clock_d0: Int32,
        clock_s0: Int64,
        targets: Pointer,
        targets_d0: Int32,
        targets_d1: Int32,
        targets_s0: Int64,
        targets_s1: Int64,
        update_velocity: Boolean,
        dt: Float32,
        status: Addressable,
        stream: CuteStreamLike,
    ) -> None:
        joints = cute.size(joint_ids, mode=[0])
        worlds = cute.size(committed, mode=[0])
        if joints > 0 and worlds > 0:
            committed_view: GMemRead[F32] = GMemRead(committed, alignment_bytes=4)
            joint_ids_view: GMemRead[I32] = GMemRead(joint_ids, alignment_bytes=4)
            joint_frames_view: GMemRead[F32] = GMemRead(joint_frames, alignment_bytes=4)
            joint_control_view: GMemWrite[F32] = GMemWrite(
                joint_control, alignment_bytes=4
            )
            if cutlass.const_expr(not self.spec.sampled):
                assert keys is not None
                keys_view: GMemRead[F32] = GMemRead(keys, alignment_bytes=4)
                keys_views = (keys_view.slice((None, 0)),)
                keys_count = cutlass.Int32(cute.size(keys, mode=[0]))
            else:
                keys_views = ()
                keys_count = cutlass.Int32(0)
            descendants_views: tuple[GMemRead[I32], ...] = (
                (GMemRead(descendants, alignment_bytes=4),)
                if descendants is not None
                else ()
            )
            masses_views: tuple[GMemRead[F32], ...] = (
                (GMemRead(masses, alignment_bytes=4),) if masses is not None else ()
            )
            gravity_views: tuple[GMemRead[F32], ...] = (
                (GMemRead(gravity, alignment_bytes=4),) if gravity is not None else ()
            )
            clock_view: GMemRead[I32] = GMemRead(
                cute.make_tensor(
                    cute.recast_ptr(clock, dtype=cutlass.Int32),
                    cute.make_layout((clock_d0,), stride=(clock_s0,)),
                ),
                alignment_bytes=4,
            )
            targets_view: GMemRead[F32] = GMemRead(
                cute.make_tensor(
                    cute.recast_ptr(targets, dtype=cutlass.Float32),
                    cute.make_layout(
                        (targets_d0, targets_d1), stride=(targets_s0, targets_s1)
                    ),
                ),
                alignment_bytes=4,
            )
            status_view: GMemWrite[I32] = GMemWrite(
                ControlStatus(
                    self.spec,
                    status.iterator,
                    cute.get(status.stride, mode=[0]),
                    cutlass.Int64(cute.get(status.stride, mode=[1])),
                ),
                alignment_bytes=4,
            )
            self.kernel(
                (),
                committed_view,
                joint_ids_view,
                joint_frames_view,
                joint_control_view,
                status_view,
                clock_view,
                keys_views,
                targets_view,
                descendants_views,
                masses_views,
                gravity_views,
                update_velocity,
                dt,
                targets_d0,
                cute.size(committed, mode=[1]),
                keys_count,
            ).launch(grid=(joints, worlds, 1), block=(1, 1, 1), stream=stream)

    @cute.kernel
    def kernel(
        self,
        action_views: tuple[GMemWrite[F32], ...],
        committed: GMemRead[F32],
        joint_ids: GMemRead[I32],
        joint_frames: GMemRead[F32],
        joint_control: GMemWrite[F32],
        status: GMemWrite[I32],
        clock: GMemRead[I32],
        keys_views: tuple[GMemRead[F32], ...],
        targets: GMemRead[F32],
        descendants_views: tuple[GMemRead[I32], ...],
        masses_views: tuple[GMemRead[F32], ...],
        gravity_views: tuple[GMemRead[F32], ...],
        update_velocity: Boolean,
        dt: Float32,
        targets_count: Int32,
        bodies_count: Int32,
        keys_count: Int32,
    ) -> None:
        joint_drive(
            action_views,
            self.spec.gravity_compensation,
            self.spec.sampled,
            self.spec.body_dofs,
            committed,
            joint_ids,
            joint_frames,
            joint_control,
            status,
            clock,
            keys_views,
            targets,
            descendants_views,
            masses_views,
            gravity_views,
            update_velocity,
            dt,
            targets_count,
            bodies_count,
            keys_count,
            False,
        )


@aot_kernel("model_control_recorded_drive_io")
@variants(
    RecordedDriveIoSpec(False, 6),
    RecordedDriveIoSpec(True, 6),
    RecordedDriveIoSpec(True, 12),
)
class RecordedDriveIoKernel(CuteKernel[RecordedDriveIoSpec]):
    @classmethod
    def default_spec(cls) -> RecordedDriveIoSpec:
        return RecordedDriveIoSpec(False, 6)

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="recorded_drive_io",
            tensors=(
                SymbolicTensorSpec(
                    "committed",
                    "float32",
                    (
                        SymDim("committed0"),
                        SymDim("committed1"),
                        SymDim("committed2"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "joint_ids",
                    "int32",
                    (
                        SymDim("joint_ids0"),
                        SymDim("joint_ids1"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "joint_frames",
                    "float32",
                    (
                        SymDim("joint_frames0"),
                        SymDim("joint_frames1"),
                        SymDim("joint_frames2"),
                        SymDim("joint_frames3"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "joint_control",
                    "float32",
                    (
                        SymDim("joint_control0"),
                        SymDim("joint_control1"),
                        SymDim("joint_control2"),
                    ),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "clock",
                    "int32",
                    (SymDim("clock0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "targets",
                    "float32",
                    (
                        SymDim("targets0"),
                        SymDim("targets1"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "descendants",
                    "int32",
                    (
                        SymDim("descendants0"),
                        SymDim("descendants1"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                    optional=True,
                    enabled=self.spec.gravity_compensation,
                ),
                SymbolicTensorSpec(
                    "masses",
                    "float32",
                    (
                        SymDim("masses0"),
                        SymDim("masses1"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                    optional=True,
                    enabled=self.spec.gravity_compensation,
                ),
                SymbolicTensorSpec(
                    "gravity",
                    "float32",
                    (
                        SymDim("gravity0"),
                        SymDim("gravity1"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                    optional=True,
                    enabled=self.spec.gravity_compensation,
                ),
                SymbolicTensorSpec(
                    "action",
                    "float32",
                    (
                        SymDim("action0"),
                        SymDim("action1"),
                    ),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "status",
                    "int32",
                    (
                        SymDim("status0"),
                        SymDim("status1"),
                    ),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
            ),
            enable_tvm_ffi=False,
        )

    def launch_config(self, n: int) -> LaunchConfig:
        assert n > 0
        return LaunchConfig(grid=(n, 1, 1), block=(1, 1, 1))

    @cute.jit
    def launch(
        self,
        committed: CuteTensorLike,
        joint_ids: CuteTensorLike,
        joint_frames: CuteTensorLike,
        joint_control: CuteTensorLike,
        clock: CuteTensorLike,
        targets: CuteTensorLike,
        descendants: CuteTensorLike | None,
        masses: CuteTensorLike | None,
        gravity: CuteTensorLike | None,
        action: CuteTensorLike,
        update_velocity: Boolean,
        dt: Float32,
        status: Addressable,
        stream: CuteStreamLike,
    ) -> None:
        joints = cute.size(joint_ids, mode=[0])
        worlds = cute.size(committed, mode=[0])
        if joints > 0 and worlds > 0:
            committed_view: GMemRead[F32] = GMemRead(committed, alignment_bytes=4)
            joint_ids_view: GMemRead[I32] = GMemRead(joint_ids, alignment_bytes=4)
            joint_frames_view: GMemRead[F32] = GMemRead(joint_frames, alignment_bytes=4)
            joint_control_view: GMemWrite[F32] = GMemWrite(
                joint_control, alignment_bytes=4
            )
            clock_view: GMemRead[I32] = GMemRead(clock, alignment_bytes=4)
            targets_view: GMemRead[F32] = GMemRead(targets, alignment_bytes=4)
            descendants_views: tuple[GMemRead[I32], ...] = (
                (GMemRead(descendants, alignment_bytes=4),)
                if descendants is not None
                else ()
            )
            masses_views: tuple[GMemRead[F32], ...] = (
                (GMemRead(masses, alignment_bytes=4),) if masses is not None else ()
            )
            gravity_views: tuple[GMemRead[F32], ...] = (
                (GMemRead(gravity, alignment_bytes=4),) if gravity is not None else ()
            )
            action_view: GMemWrite[F32] = GMemWrite(action, alignment_bytes=4)
            status_view: GMemWrite[I32] = GMemWrite(
                ControlStatus(
                    self.spec,
                    status.iterator,
                    cute.get(status.stride, mode=[0]),
                    cutlass.Int64(cute.get(status.stride, mode=[1])),
                ),
                alignment_bytes=4,
            )
            self.kernel(
                (action_view,),
                committed_view,
                joint_ids_view,
                joint_frames_view,
                joint_control_view,
                status_view,
                clock_view,
                (),
                targets_view,
                descendants_views,
                masses_views,
                gravity_views,
                update_velocity,
                dt,
                cute.size(targets, mode=[0]),
                cute.size(committed, mode=[1]),
                cutlass.Int32(0),
            ).launch(grid=(joints, worlds, 1), block=(1, 1, 1), stream=stream)

    @cute.kernel
    def kernel(
        self,
        action_views: tuple[GMemWrite[F32], ...],
        committed: GMemRead[F32],
        joint_ids: GMemRead[I32],
        joint_frames: GMemRead[F32],
        joint_control: GMemWrite[F32],
        status: GMemWrite[I32],
        clock: GMemRead[I32],
        keys_views: tuple[GMemRead[F32], ...],
        targets: GMemRead[F32],
        descendants_views: tuple[GMemRead[I32], ...],
        masses_views: tuple[GMemRead[F32], ...],
        gravity_views: tuple[GMemRead[F32], ...],
        update_velocity: Boolean,
        dt: Float32,
        targets_count: Int32,
        bodies_count: Int32,
        keys_count: Int32,
    ) -> None:
        joint_drive(
            action_views,
            self.spec.gravity_compensation,
            True,
            self.spec.body_dofs,
            committed,
            joint_ids,
            joint_frames,
            joint_control,
            status,
            clock,
            keys_views,
            targets,
            descendants_views,
            masses_views,
            gravity_views,
            update_velocity,
            dt,
            targets_count,
            bodies_count,
            keys_count,
            True,
        )
