"""Joint initialization and constraint kernels."""

from cutlass.cute import Int32
from kCuteDSL.aot import AotSpec, SymbolicTensorSpec, SymDim, aot_kernel, variants
from kCuteDSL.core import CuteKernel, GMemRead, GMemReadWrite, GMemWrite, LaunchConfig
from kCuteDSL.dsl import cute, cutlass
from kCuteDSL.types import F32, I32, CuteStreamLike, CuteTensorLike

from enjade.backend.device.spec import Addressable
from enjade.backend.math.common import sym_index
from enjade.backend.views.common import local_arrays
from enjade.core.fields.spec import Field
from enjade.core.layout.body_math.common import quaternion_matrix
from enjade.interactions.joint.joint_ops.common import affine_joint_geometry
from enjade.interactions.joint.joint_ops.components import JointDiagnostic, JointError
from enjade.interactions.joint.joint_ops.spec import (
    JointInitSpec,
    JointIOStateSpec,
    JointStateSpec,
)
from enjade.interactions.joint.joint_ops.workspace import JointWorkspace


@aot_kernel("model_joint_initialize_6d")
class Initialize6DKernel(CuteKernel[JointInitSpec]):
    @classmethod
    def default_spec(cls) -> JointInitSpec:
        return JointInitSpec()

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="initialize_6d",
            tensors=(
                SymbolicTensorSpec(
                    "pose",
                    "float32",
                    (SymDim("pose0"), SymDim("pose1"), SymDim("pose2")),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "frames",
                    "float32",
                    (
                        SymDim("frames0"),
                        SymDim("frames1"),
                        SymDim("frames2"),
                        SymDim("frames3"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "error",
                    "int32",
                    (SymDim("error0"),),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "ids",
                    "int32",
                    (SymDim("ids0"), SymDim("ids1")),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "values",
                    "float32",
                    (SymDim("values0"), SymDim("values1"), SymDim("values2")),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
            ),
            enable_tvm_ffi=False,
        )

    def launch_config(self, joints: int, worlds: int) -> LaunchConfig:
        return LaunchConfig(grid=((joints + 31) // 32, worlds, 1), block=(32, 1, 1))

    @cute.jit
    def launch(
        self,
        pose: CuteTensorLike,
        frames: CuteTensorLike,
        error: Addressable,
        ids: CuteTensorLike,
        values: CuteTensorLike,
        stream: CuteStreamLike,
    ) -> None:
        joints, worlds = cute.size(ids, mode=[0]), cute.size(pose, mode=[0])
        if joints > 0 and worlds > 0:
            self.kernel(
                GMemRead(pose, alignment_bytes=4),
                GMemRead(frames, alignment_bytes=4),
                GMemWrite(error, alignment_bytes=4),
                JointError(self.spec, error.iterator),
                GMemRead(ids, alignment_bytes=4),
                GMemWrite(values, alignment_bytes=4),
                joints,
            ).launch(
                grid=(cute.ceil_div(joints, 32), worlds, 1),
                block=(32, 1, 1),
                stream=stream,
            )

    @cute.kernel
    def kernel(
        self,
        pose: GMemRead[F32],
        frames: GMemRead[F32],
        error: GMemWrite[I32],
        joint_error: JointError,
        ids: GMemRead[I32],
        values: GMemWrite[F32],
        ids_extent0: Int32,
    ) -> None:
        _block, world = cute.arch.block_idx()[0:2]
        for _lane in cutlass.range(
            cute.arch.thread_idx()[0], 32, cute.arch.block_dim()[0]
        ):
            joint = _block * 32 + _lane
            if joint < ids_extent0:
                axes = cute.make_rmem_tensor(
                    cute.make_ordered_layout((2, 3, 3), order=(2, 1, 0)),
                    cutlass.Float32,
                )
                points = cute.make_rmem_tensor(
                    cute.make_ordered_layout((2, 3), order=(1, 0)), cutlass.Float32
                )
                for side in cutlass.range_constexpr(2):
                    body = cutlass.Int32(cutlass.Int32(ids.load((joint, side))))
                    q = cute.make_rmem_tensor(cute.make_layout((4,)), cutlass.Float32)
                    r, u = local_arrays(2, (3, 3), cutlass.Float32)
                    for k in cutlass.range_constexpr(4):
                        q[k] = (
                            pose.load((world, max(body, 0), k + 3))
                            if body >= 0
                            else cutlass.Float32(k == 0)
                        )
                    quaternion_matrix(q, r)
                    for k in cutlass.range_constexpr(4):
                        q[k] = frames.load((world, joint, side, k + 3))
                    quaternion_matrix(q, u)
                    for i in cutlass.range_constexpr(3):
                        value = cutlass.Float32(0)
                        for k in cutlass.range_constexpr(3):
                            value += r[i, k] * frames.load((world, joint, side, k))
                        points[side, i] = value + (
                            pose.load((world, max(body, 0), i))
                            if body >= 0
                            else cutlass.Float32(0)
                        )
                        for k in cutlass.range_constexpr(3):
                            axes[side, i, k] = 0.0
                            for h in cutlass.range_constexpr(3):
                                axes[side, i, k] += r[i, h] * u[h, k]
                coordinate = cutlass.Float32(0)
                if cutlass.Int32(cutlass.Int32(ids.load((joint, 2)))) == 1:
                    x = cutlass.Float32(0)
                    y = cutlass.Float32(0)
                    for i in cutlass.range_constexpr(3):
                        x += axes[0, i, 0] * axes[1, i, 0]
                        y += axes[0, i, 1] * axes[1, i, 0]
                    if x * x + y * y < 1e-10:
                        joint_error.invalid()
                    coordinate = cute.math.atan2(y, x)
                elif cutlass.Int32(cutlass.Int32(ids.load((joint, 2)))) == 2:
                    for i in cutlass.range_constexpr(3):
                        coordinate += axes[0, i, 2] * (points[1, i] - points[0, i])
                values.store(cutlass.Float32(coordinate), (world, joint, 0))
                values.store(cutlass.Float32(coordinate), (world, joint, 1))
                values.store(0.0, (world, joint, 2))


@aot_kernel("model_joint_joint_state")
@variants(
    JointStateSpec(0, 12),
    JointStateSpec(1, 6),
    JointStateSpec(1, 12),
    JointStateSpec(2, 6),
    JointStateSpec(2, 12),
    JointStateSpec(3, 6),
    JointStateSpec(3, 12),
    JointStateSpec(4, 6),
    JointStateSpec(4, 12),
)
class JointStateKernel(CuteKernel[JointStateSpec]):
    @classmethod
    def default_spec(cls) -> JointStateSpec:
        return JointStateSpec(0, 12)

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="joint_state",
            tensors=(
                SymbolicTensorSpec(
                    "pose",
                    "float32",
                    (SymDim("pose0"), SymDim("pose1"), SymDim("pose2")),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "diagnostic",
                    "int32",
                    (SymDim("diagnostic0"), SymDim("diagnostic1")),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "ids",
                    "int32",
                    (SymDim("ids0"), SymDim("ids1")),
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
                    "params",
                    "float32",
                    (SymDim("params0"), SymDim("params1"), SymDim("params2")),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "values",
                    "float32",
                    (SymDim("values0"), SymDim("values1"), SymDim("values2")),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "integers",
                    "int32",
                    (SymDim("integers0"), SymDim("integers1")),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "scalars",
                    "float32",
                    (SymDim("scalars0"), SymDim("scalars1")),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "status",
                    "int32",
                    (SymDim("status0"), SymDim("status1")),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "error",
                    "float32",
                    (SymDim("error0"), SymDim("error1"), SymDim("error2")),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "multiplier",
                    "float32",
                    (
                        SymDim("multiplier0"),
                        SymDim("multiplier1"),
                        SymDim("multiplier2"),
                    ),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "control",
                    "float32",
                    (SymDim("control0"), SymDim("control1"), SymDim("control2")),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "response",
                    "float32",
                    (SymDim("response0"), SymDim("response1"), SymDim("response2")),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "partial",
                    "float32",
                    (SymDim("partial0"), SymDim("partial1"), SymDim("partial2")),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "cross",
                    "float32",
                    (
                        SymDim("cross0"),
                        SymDim("cross1"),
                        SymDim("cross2"),
                        SymDim("cross3"),
                    ),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
            ),
            enable_tvm_ffi=False,
        )

    def launch_config(self, joints: int, worlds: int) -> LaunchConfig:
        blocks = joints if self.spec.mode == 2 else (joints + 31) // 32
        return LaunchConfig(grid=(blocks, worlds, 1), block=(32, 1, 1))

    @cute.jit
    def launch(
        self,
        pose: CuteTensorLike,
        diagnostic: Addressable,
        ids: CuteTensorLike,
        joint_frames: CuteTensorLike,
        params: CuteTensorLike,
        values: CuteTensorLike,
        integers: CuteTensorLike,
        scalars: CuteTensorLike,
        status: CuteTensorLike,
        error: CuteTensorLike,
        multiplier: CuteTensorLike,
        control: CuteTensorLike,
        response: CuteTensorLike,
        partial: CuteTensorLike,
        cross: CuteTensorLike,
        stream: CuteStreamLike,
    ) -> None:
        joints, worlds = cute.size(ids, mode=[0]), cute.size(pose, mode=[0])
        if joints > 0 and worlds > 0:
            pose_view: GMemRead[F32] = GMemRead(pose, alignment_bytes=4)
            diagnostic_view: GMemReadWrite[I32] = GMemReadWrite(
                diagnostic, alignment_bytes=4
            )
            ids_view: GMemRead[I32] = GMemRead(ids, alignment_bytes=4)
            joint_frames_view: GMemRead[F32] = GMemRead(joint_frames, alignment_bytes=4)
            params_view: GMemRead[F32] = GMemRead(params, alignment_bytes=4)
            values_view: GMemReadWrite[F32] = GMemReadWrite(values, alignment_bytes=4)
            integers_view: GMemRead[I32] = GMemRead(integers, alignment_bytes=4)
            scalars_view: GMemRead[F32] = GMemRead(scalars, alignment_bytes=4)
            status_view: GMemRead[I32] = GMemRead(status, alignment_bytes=4)
            error_view: GMemWrite[F32] = GMemWrite(error, alignment_bytes=4)
            multiplier_view: GMemReadWrite[F32] = GMemReadWrite(
                multiplier, alignment_bytes=4
            )
            control_view: GMemRead[F32] = GMemRead(control, alignment_bytes=4)
            response_view: GMemWrite[F32] = GMemWrite(response, alignment_bytes=4)
            partial_view: GMemWrite[F32] = GMemWrite(partial, alignment_bytes=4)
            cross_view: GMemWrite[F32] = GMemWrite(cross, alignment_bytes=4)
            joint_diagnostic = JointDiagnostic(
                self.spec, diagnostic.iterator, cutlass.Int64(diagnostic.stride[0])
            )
            self.kernel(
                pose_view,
                diagnostic_view,
                ids_view,
                joint_frames_view,
                params_view,
                values_view,
                integers_view,
                scalars_view,
                status_view,
                error_view,
                multiplier_view,
                control_view,
                response_view,
                partial_view,
                cross_view,
                joint_diagnostic,
                joints,
            ).launch(
                grid=(
                    joints
                    if cutlass.const_expr(self.spec.mode == 2)
                    else cute.ceil_div(joints, 32),
                    worlds,
                    1,
                ),
                block=(32, 1, 1),
                stream=stream,
            )

    @cute.kernel
    def kernel(
        self,
        pose: GMemRead[F32],
        diagnostic: GMemReadWrite[I32],
        ids: GMemRead[I32],
        joint_frames: GMemRead[F32],
        params: GMemRead[F32],
        values: GMemReadWrite[F32],
        integers: GMemRead[I32],
        scalars: GMemRead[F32],
        status: GMemRead[I32],
        error: GMemWrite[F32],
        multiplier: GMemReadWrite[F32],
        control: GMemRead[F32],
        response: GMemWrite[F32],
        partial: GMemWrite[F32],
        cross: GMemWrite[F32],
        joint_diagnostic: JointDiagnostic,
        joints: Int32,
    ) -> None:
        columns = 2 * self.spec.body_dofs
        block, w = cute.arch.block_idx()[0:2]
        thread = cute.arch.thread_idx()[0]
        # Only matrix assembly shares one joint across the warp.
        joint = block
        width = 1 if cutlass.const_expr(self.spec.body_dofs == 12) else columns
        evaluate = (
            thread < columns
            if cutlass.const_expr(self.spec.body_dofs == 12)
            else thread == 0
        )
        if cutlass.const_expr(self.spec.mode != 2):
            joint = 32 * block + thread
            evaluate = joint < joints
        rows = cute.make_rmem_tensor(
            cute.make_ordered_layout((13, width), order=(1, 0)), cutlass.Float32
        )
        weights = cute.make_rmem_tensor(cute.make_layout((13,)), cutlass.Float32)
        forces = cute.make_rmem_tensor(cute.make_layout((13,)), cutlass.Float32)
        if evaluate:
            C = cute.make_rmem_tensor(cute.make_layout((12,)), cutlass.Float32)
            if cutlass.const_expr(self.spec.mode == 2):
                jacobian = rows
            else:
                jacobian = cute.make_rmem_tensor(
                    cute.make_ordered_layout((12, columns), order=(1, 0)),
                    cutlass.Float32,
                )
            q = cute.make_rmem_tensor(cute.make_layout((1,)), cutlass.Float32)
            g = cute.make_rmem_tensor(cute.make_layout((width,)), cutlass.Float32)
            valid = cute.make_rmem_tensor(cute.make_layout((1,)), cutlass.Int32)
            if cutlass.const_expr(self.spec.body_dofs == 12):
                poses = cute.make_rmem_tensor(
                    cute.make_ordered_layout((2, 12), order=(1, 0)), cutlass.Float32
                )
                frames = cute.make_rmem_tensor(
                    cute.make_ordered_layout((2, 7), order=(1, 0)), cutlass.Float32
                )
                for side in cutlass.range_constexpr(2):
                    body = cutlass.Int32(ids.load((joint, side)))
                    for a in cutlass.range_constexpr(12):
                        poses[side, a] = (
                            cutlass.Float32(pose.load((w, max(0, body), a)))
                            if body >= 0
                            else cutlass.Float32(a >= 3 and (a - 3) // 3 == a % 3)
                        )
                    for a in cutlass.range_constexpr(7):
                        frames[side, a] = joint_frames.load((w, joint, side, a))
                affine_joint_geometry(
                    poses,
                    frames,
                    cutlass.Int32(ids.load((joint, 2))),
                    cutlass.Float32(params.load((w, joint, 0))),
                    C,
                    jacobian,
                    q,
                    g,
                    valid,
                    self.spec.mode == 2,
                )
            else:
                point, lever = local_arrays(2, (2, 3))
                axes = cute.make_rmem_tensor(
                    cute.make_ordered_layout((2, 3, 3), order=(2, 1, 0)),
                    cutlass.Float32,
                )
                for side in cutlass.range_constexpr(2):
                    body = cutlass.Int32(cutlass.Int32(ids.load((joint, side))))
                    quat = cute.make_rmem_tensor(
                        cute.make_layout((4,)), cutlass.Float32
                    )
                    R, U = local_arrays(2, (3, 3))
                    for i in cutlass.range_constexpr(4):
                        quat[i] = (
                            cutlass.Float32(pose.load((w, max(body, 0), 3 + i)))
                            if body >= 0
                            else cutlass.Float32(i == 0)
                        )
                    quaternion_matrix(quat, R)
                    for i in cutlass.range_constexpr(4):
                        quat[i] = cutlass.Float32(
                            joint_frames.load((w, joint, side, 3 + i))
                        )
                    quaternion_matrix(quat, U)
                    for i in cutlass.range_constexpr(3):
                        lever[side, i] = 0.0
                        for k in cutlass.range_constexpr(3):
                            lever[side, i] += R[i, k] * cutlass.Float32(
                                joint_frames.load((w, joint, side, k))
                            )
                        point[side, i] = lever[side, i]
                        if body >= 0:
                            point[side, i] += cutlass.Float32(pose.load((w, body, i)))
                        for k in cutlass.range_constexpr(3):
                            axes[side, i, k] = 0.0
                            for h in cutlass.range_constexpr(3):
                                axes[side, i, k] += R[i, h] * U[h, k]
                d = cute.make_rmem_tensor(cute.make_layout((3,)), cutlass.Float32)
                for i in cutlass.range_constexpr(3):
                    d[i] = point[1, i] - point[0, i]
                for row in cutlass.range_constexpr(12):
                    C[row], g[row] = (0.0, 0.0)
                    for a in cutlass.range_constexpr(12):
                        jacobian[row, a] = 0.0
                kind = cutlass.Int32(cutlass.Int32(ids.load((joint, 2))))
                for i in cutlass.range_constexpr(3):
                    j, k = ((i + 1) % 3, (i + 2) % 3)
                    if kind != 2:
                        C[i] = d[i]
                        jacobian[i, i], jacobian[i, 6 + i] = (-1.0, 1.0)
                        jacobian[i, 3 + j], jacobian[i, 3 + k] = (
                            -lever[0, k],
                            lever[0, j],
                        )
                        jacobian[i, 9 + j], jacobian[i, 9 + k] = (
                            lever[1, k],
                            -lever[1, j],
                        )
                    if kind == 0 or kind == 2 or (kind == 1 and i == 2):
                        for a in cutlass.range_constexpr(3):
                            b, c = ((a + 1) % 3, (a + 2) % 3)
                            row = 3 + 3 * i + a
                            ell = cutlass.Float32(
                                cutlass.Float32(params.load((w, joint, 0)))
                            )
                            C[row] = ell * (axes[1, a, i] - axes[0, a, i])
                            jacobian[row, 3 + b], jacobian[row, 3 + c] = (
                                -ell * axes[0, c, i],
                                ell * axes[0, b, i],
                            )
                            jacobian[row, 9 + b], jacobian[row, 9 + c] = (
                                ell * axes[1, c, i],
                                -ell * axes[1, b, i],
                            )
                q[0] = 0.0
                valid[0] = 1
                if kind == 2:
                    for axis in cutlass.range_constexpr(3):
                        value = cutlass.Float32(0)
                        for i in cutlass.range_constexpr(3):
                            value += axes[0, i, axis] * d[i]
                            j, k = ((i + 1) % 3, (i + 2) % 3)
                            parent_rot = (
                                axes[0, j, axis] * d[k]
                                - axes[0, k, axis] * d[j]
                                - (
                                    lever[0, j] * axes[0, k, axis]
                                    - lever[0, k] * axes[0, j, axis]
                                )
                            )
                            child_rot = (
                                lever[1, j] * axes[0, k, axis]
                                - lever[1, k] * axes[0, j, axis]
                            )
                            if axis < 2:
                                jacobian[axis, i], jacobian[axis, 6 + i] = (
                                    -axes[0, i, axis],
                                    axes[0, i, axis],
                                )
                                jacobian[axis, 3 + i], jacobian[axis, 9 + i] = (
                                    parent_rot,
                                    child_rot,
                                )
                            else:
                                g[i], g[6 + i] = (-axes[0, i, axis], axes[0, i, axis])
                                g[3 + i], g[9 + i] = (parent_rot, child_rot)
                        if axis < 2:
                            C[axis] = value
                        else:
                            q[0] = value
                elif kind == 1:
                    x = cutlass.Float32(0)
                    y = cutlass.Float32(0)
                    for i in cutlass.range_constexpr(3):
                        x += axes[0, i, 0] * axes[1, i, 0]
                        y += axes[0, i, 1] * axes[1, i, 0]
                    square = x * x + y * y
                    if square < 1e-10:
                        valid[0] = 0
                    q[0] = cute.math.atan2(y, x)
                    for i in cutlass.range_constexpr(3):
                        j, k = ((i + 1) % 3, (i + 2) % 3)
                        gradient = (
                            x
                            * (
                                axes[1, j, 0] * axes[0, k, 1]
                                - axes[1, k, 0] * axes[0, j, 1]
                            )
                            - y
                            * (
                                axes[1, j, 0] * axes[0, k, 0]
                                - axes[1, k, 0] * axes[0, j, 0]
                            )
                        ) / max(square, 1e-10)
                        g[3 + i], g[9 + i] = (-gradient, gradient)
            dt = cutlass.Float32(
                scalars.load((w, cutlass.Int32(integers.load((0, Field.dt)))))
            )
            angle = cutlass.Float32(q[0])
            if self.spec.mode != 0 and cutlass.Int32(ids.load((joint, 2))) == 1:
                reference_index = 1
                if cutlass.const_expr(self.spec.mode == 1):
                    reference_index = 0
                reference = values.load((w, joint, reference_index))
                delta = angle - reference
                angle = reference + cute.math.atan2(
                    cute.math.sin(delta), cute.math.cos(delta)
                )
            if valid[0] == 0 and (self.spec.mode != 2 or thread == 0):
                joint_diagnostic.invalid(w)
            if cutlass.const_expr(self.spec.mode == 0):
                values.store(angle, (w, joint, 0))
                values.store(angle, (w, joint, 1))
                values.store(0.0, (w, joint, 2))
                for r in cutlass.range_constexpr(12):
                    error.store(C[r], (w, joint, r))
            elif cutlass.const_expr(self.spec.mode == 1):
                values.store(cutlass.Float32(values.load((w, joint, 0))), (w, joint, 1))
                for r in cutlass.range_constexpr(12):
                    multiplier.store(
                        cutlass.Float32(multiplier.load((w, joint, r)))
                        * cutlass.Float32(params.load((w, joint, 2))),
                        (w, joint, r),
                    )
            elif cutlass.const_expr(self.spec.mode == 2):
                for r in cutlass.range_constexpr(12):
                    weights[r] = cutlass.Float32(params.load((w, joint, 1)))
                    forces[r] = (
                        -cutlass.Float32(multiplier.load((w, joint, r)))
                        - cutlass.Float32(params.load((w, joint, 1))) * C[r]
                    )
                kp, kd = (
                    cutlass.Float32(control.load((w, joint, 3))),
                    cutlass.Float32(control.load((w, joint, 4))),
                )
                weights[12] = kp + kd / dt
                target = cutlass.Float32(control.load((w, joint, 0)))
                effort = cutlass.Float32(control.load((w, joint, 2)))
                forces[12] = (
                    effort
                    - kp * (angle - target)
                    - kd
                    * (
                        (angle - cutlass.Float32(values.load((w, joint, 1)))) / dt
                        - cutlass.Float32(control.load((w, joint, 1)))
                    )
                )
                for a in cutlass.range_constexpr(width):
                    rows[12, a] = g[a]
                if thread == 0:
                    for r in cutlass.range_constexpr(13):
                        response.store(forces[r], (w, joint, r))
            elif cutlass.const_expr(self.spec.mode == 3):
                if (
                    cutlass.Int32(status.load((w, 2))) == 0
                    and diagnostic.load((w, 0)) == 0
                    and (diagnostic.load((w, 1)) == 0)
                    and (diagnostic.load((w, 2)) == 0)
                ):
                    for r in cutlass.range_constexpr(12):
                        multiplier.store(
                            multiplier.load((w, joint, r))
                            + params.load((w, joint, 1)) * C[r],
                            (w, joint, r),
                        )
            elif cutlass.const_expr(self.spec.mode == 4):
                status_active = cutlass.Int32(status.load((w, 2))) == 0
                if status_active:
                    values.store(angle, (w, joint, 0))
                    speed = (angle - cutlass.Float32(values.load((w, joint, 1)))) / dt
                    values.store(speed, (w, joint, 2))
                    for r in cutlass.range_constexpr(12):
                        error.store(C[r], (w, joint, r))
        if cutlass.const_expr(self.spec.mode == 2):
            scratch = cutlass.utils.SmemAllocator().allocate_tensor(
                cutlass.Float32,
                cute.make_layout((13 * columns + 26,)),
                byte_alignment=4,
            )
            with JointWorkspace(self.spec, scratch) as workspace:
                with workspace.produce_stage() as scratch_write:
                    if evaluate:
                        for r in cutlass.range_constexpr(13):
                            for a in cutlass.range_constexpr(width):
                                scratch_write.store(
                                    rows[r, a], r * columns + thread + a
                                )
                    if thread == 0:
                        for r in cutlass.range_constexpr(13):
                            scratch_write.store(weights[r], 13 * columns + r)
                            scratch_write.store(forces[r], 13 * columns + 13 + r)
                cute.arch.sync_threads()
                with workspace.consume_stage() as scratch_consumer:
                    scratch_read = scratch_consumer.as_read_view()
                    for work in cutlass.range(
                        cute.arch.thread_idx()[0],
                        3 * self.spec.body_dofs * self.spec.body_dofs + columns,
                        cute.arch.block_dim()[0],
                    ):
                        value = cutlass.Float32(0)
                        if work < 2 * self.spec.body_dofs * self.spec.body_dofs:
                            side = work // (self.spec.body_dofs * self.spec.body_dofs)
                            a, b = (
                                work
                                % (self.spec.body_dofs * self.spec.body_dofs)
                                // self.spec.body_dofs,
                                work % self.spec.body_dofs,
                            )
                            if a <= b:
                                for r in cutlass.range(13):
                                    value += (
                                        scratch_read.load(13 * columns + r)
                                        * scratch_read.load(
                                            r * columns
                                            + (self.spec.body_dofs * side + a)
                                        )
                                        * scratch_read.load(
                                            r * columns
                                            + (self.spec.body_dofs * side + b)
                                        )
                                    )
                                partial.store(
                                    value,
                                    (
                                        w,
                                        2 * joint + side,
                                        self.spec.body_dofs
                                        + sym_index(a, b, self.spec.body_dofs),
                                    ),
                                )
                        elif work < 3 * self.spec.body_dofs * self.spec.body_dofs:
                            at = work - 2 * self.spec.body_dofs * self.spec.body_dofs
                            a, b = (at // self.spec.body_dofs, at % self.spec.body_dofs)
                            side = cutlass.Int32(
                                cutlass.Int32(ids.load((joint, 0)))
                                > cutlass.Int32(ids.load((joint, 1)))
                            )
                            for r in cutlass.range(13):
                                value += (
                                    scratch_read.load(
                                        r * columns + (self.spec.body_dofs * side + a)
                                    )
                                    * scratch_read.load(13 * columns + r)
                                    * scratch_read.load(
                                        r * columns
                                        + (self.spec.body_dofs * (1 - side) + b)
                                    )
                                )
                            cross.store(value, (w, joint, a, b))
                        else:
                            dof = work - 3 * self.spec.body_dofs * self.spec.body_dofs
                            for r in cutlass.range(13):
                                value += scratch_read.load(
                                    r * columns + dof
                                ) * scratch_read.load(13 * columns + 13 + r)
                            partial.store(
                                value,
                                (
                                    w,
                                    2 * joint + dof // self.spec.body_dofs,
                                    dof % self.spec.body_dofs,
                                ),
                            )


@aot_kernel("model_joint_joint_state_io")
@variants(
    JointIOStateSpec(0, 2, 6),
    JointIOStateSpec(0, 2, 12),
    JointIOStateSpec(0, 4, 6),
    JointIOStateSpec(0, 4, 12),
    JointIOStateSpec(2, 2, 6),
    JointIOStateSpec(2, 2, 12),
    JointIOStateSpec(2, 4, 6),
    JointIOStateSpec(2, 4, 12),
)
class JointIOStateKernel(CuteKernel[JointIOStateSpec]):
    @classmethod
    def default_spec(cls) -> JointIOStateSpec:
        return JointIOStateSpec(0, 2, 6)

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="joint_state_io",
            tensors=(
                SymbolicTensorSpec(
                    "pose",
                    "float32",
                    (SymDim("pose0"), SymDim("pose1"), SymDim("pose2")),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "diagnostic",
                    "int32",
                    (SymDim("diagnostic0"), SymDim("diagnostic1")),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "ids",
                    "int32",
                    (SymDim("ids0"), SymDim("ids1")),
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
                    "params",
                    "float32",
                    (SymDim("params0"), SymDim("params1"), SymDim("params2")),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "values",
                    "float32",
                    (SymDim("values0"), SymDim("values1"), SymDim("values2")),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "integers",
                    "int32",
                    (SymDim("integers0"), SymDim("integers1")),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "scalars",
                    "float32",
                    (SymDim("scalars0"), SymDim("scalars1")),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "status",
                    "int32",
                    (SymDim("status0"), SymDim("status1")),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "error",
                    "float32",
                    (SymDim("error0"), SymDim("error1"), SymDim("error2")),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "multiplier",
                    "float32",
                    (
                        SymDim("multiplier0"),
                        SymDim("multiplier1"),
                        SymDim("multiplier2"),
                    ),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "control",
                    "float32",
                    (SymDim("control0"), SymDim("control1"), SymDim("control2")),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "response",
                    "float32",
                    (SymDim("response0"), SymDim("response1"), SymDim("response2")),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "partial",
                    "float32",
                    (SymDim("partial0"), SymDim("partial1"), SymDim("partial2")),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "cross",
                    "float32",
                    (
                        SymDim("cross0"),
                        SymDim("cross1"),
                        SymDim("cross2"),
                        SymDim("cross3"),
                    ),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "public",
                    "float32",
                    (SymDim("public0"), SymDim("public1"), SymDim("public2")),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
            ),
            enable_tvm_ffi=False,
        )

    def launch_config(self, joints: int, worlds: int) -> LaunchConfig:
        blocks = joints if self.spec.mode == 2 else (joints + 31) // 32
        return LaunchConfig(grid=(blocks, worlds, 1), block=(32, 1, 1))

    @cute.jit
    def launch(
        self,
        pose: CuteTensorLike,
        diagnostic: Addressable,
        ids: CuteTensorLike,
        joint_frames: CuteTensorLike,
        params: CuteTensorLike,
        values: CuteTensorLike,
        integers: CuteTensorLike,
        scalars: CuteTensorLike,
        status: CuteTensorLike,
        error: CuteTensorLike,
        multiplier: CuteTensorLike,
        control: CuteTensorLike,
        response: CuteTensorLike,
        partial: CuteTensorLike,
        cross: CuteTensorLike,
        public: CuteTensorLike,
        stream: CuteStreamLike,
    ) -> None:
        joints, worlds = cute.size(ids, mode=[0]), cute.size(pose, mode=[0])
        if joints > 0 and worlds > 0:
            pose_view: GMemRead[F32] = GMemRead(pose, alignment_bytes=4)
            diagnostic_view: GMemReadWrite[I32] = GMemReadWrite(
                diagnostic, alignment_bytes=4
            )
            ids_view: GMemRead[I32] = GMemRead(ids, alignment_bytes=4)
            joint_frames_view: GMemRead[F32] = GMemRead(joint_frames, alignment_bytes=4)
            params_view: GMemRead[F32] = GMemRead(params, alignment_bytes=4)
            values_view: GMemReadWrite[F32] = GMemReadWrite(values, alignment_bytes=4)
            integers_view: GMemRead[I32] = GMemRead(integers, alignment_bytes=4)
            scalars_view: GMemRead[F32] = GMemRead(scalars, alignment_bytes=4)
            status_view: GMemRead[I32] = GMemRead(status, alignment_bytes=4)
            error_view: GMemWrite[F32] = GMemWrite(error, alignment_bytes=4)
            multiplier_view: GMemReadWrite[F32] = GMemReadWrite(
                multiplier, alignment_bytes=4
            )
            control_view: GMemReadWrite[F32] = GMemReadWrite(control, alignment_bytes=4)
            response_view: GMemWrite[F32] = GMemWrite(response, alignment_bytes=4)
            partial_view: GMemWrite[F32] = GMemWrite(partial, alignment_bytes=4)
            cross_view: GMemWrite[F32] = GMemWrite(cross, alignment_bytes=4)
            public_view: GMemReadWrite[F32] = GMemReadWrite(public, alignment_bytes=4)
            joint_diagnostic = JointDiagnostic(
                self.spec, diagnostic.iterator, cutlass.Int64(diagnostic.stride[0])
            )
            self.kernel(
                pose_view,
                diagnostic_view,
                ids_view,
                joint_frames_view,
                params_view,
                values_view,
                integers_view,
                scalars_view,
                status_view,
                error_view,
                multiplier_view,
                control_view,
                response_view,
                partial_view,
                cross_view,
                public_view,
                joint_diagnostic,
                joints,
            ).launch(
                grid=(
                    joints
                    if cutlass.const_expr(self.spec.mode == 2)
                    else cute.ceil_div(joints, 32),
                    worlds,
                    1,
                ),
                block=(32, 1, 1),
                stream=stream,
            )

    @cute.kernel
    def kernel(
        self,
        pose: GMemRead[F32],
        diagnostic: GMemReadWrite[I32],
        ids: GMemRead[I32],
        joint_frames: GMemRead[F32],
        params: GMemRead[F32],
        values: GMemReadWrite[F32],
        integers: GMemRead[I32],
        scalars: GMemRead[F32],
        status: GMemRead[I32],
        error: GMemWrite[F32],
        multiplier: GMemReadWrite[F32],
        control: GMemReadWrite[F32],
        response: GMemWrite[F32],
        partial: GMemWrite[F32],
        cross: GMemWrite[F32],
        public: GMemReadWrite[F32],
        joint_diagnostic: JointDiagnostic,
        joints: Int32,
    ) -> None:
        columns = 2 * self.spec.body_dofs
        block, w = cute.arch.block_idx()[0:2]
        thread = cute.arch.thread_idx()[0]
        # Only matrix assembly shares one joint across the warp.
        joint = block
        width = 1 if cutlass.const_expr(self.spec.body_dofs == 12) else columns
        evaluate = (
            thread < columns
            if cutlass.const_expr(self.spec.body_dofs == 12)
            else thread == 0
        )
        if cutlass.const_expr(self.spec.mode != 2):
            joint = 32 * block + thread
            evaluate = joint < joints
        rows = cute.make_rmem_tensor(
            cute.make_ordered_layout((13, width), order=(1, 0)), cutlass.Float32
        )
        weights = cute.make_rmem_tensor(cute.make_layout((13,)), cutlass.Float32)
        forces = cute.make_rmem_tensor(cute.make_layout((13,)), cutlass.Float32)
        if evaluate:
            C = cute.make_rmem_tensor(cute.make_layout((12,)), cutlass.Float32)
            if cutlass.const_expr(self.spec.mode == 2):
                jacobian = rows
            else:
                jacobian = cute.make_rmem_tensor(
                    cute.make_ordered_layout((12, columns), order=(1, 0)),
                    cutlass.Float32,
                )
            q = cute.make_rmem_tensor(cute.make_layout((1,)), cutlass.Float32)
            g = cute.make_rmem_tensor(cute.make_layout((width,)), cutlass.Float32)
            valid = cute.make_rmem_tensor(cute.make_layout((1,)), cutlass.Int32)
            if cutlass.const_expr(self.spec.body_dofs == 12):
                poses = cute.make_rmem_tensor(
                    cute.make_ordered_layout((2, 12), order=(1, 0)), cutlass.Float32
                )
                frames = cute.make_rmem_tensor(
                    cute.make_ordered_layout((2, 7), order=(1, 0)), cutlass.Float32
                )
                for side in cutlass.range_constexpr(2):
                    body = cutlass.Int32(ids.load((joint, side)))
                    for a in cutlass.range_constexpr(12):
                        poses[side, a] = (
                            cutlass.Float32(pose.load((w, max(0, body), a)))
                            if body >= 0
                            else cutlass.Float32(a >= 3 and (a - 3) // 3 == a % 3)
                        )
                    for a in cutlass.range_constexpr(7):
                        frames[side, a] = joint_frames.load((w, joint, side, a))
                affine_joint_geometry(
                    poses,
                    frames,
                    cutlass.Int32(ids.load((joint, 2))),
                    cutlass.Float32(params.load((w, joint, 0))),
                    C,
                    jacobian,
                    q,
                    g,
                    valid,
                    self.spec.mode == 2,
                )
            else:
                point, lever = local_arrays(2, (2, 3))
                axes = cute.make_rmem_tensor(
                    cute.make_ordered_layout((2, 3, 3), order=(2, 1, 0)),
                    cutlass.Float32,
                )
                for side in cutlass.range_constexpr(2):
                    body = cutlass.Int32(cutlass.Int32(ids.load((joint, side))))
                    quat = cute.make_rmem_tensor(
                        cute.make_layout((4,)), cutlass.Float32
                    )
                    R, U = local_arrays(2, (3, 3))
                    for i in cutlass.range_constexpr(4):
                        quat[i] = (
                            cutlass.Float32(pose.load((w, max(body, 0), 3 + i)))
                            if body >= 0
                            else cutlass.Float32(i == 0)
                        )
                    quaternion_matrix(quat, R)
                    for i in cutlass.range_constexpr(4):
                        quat[i] = cutlass.Float32(
                            joint_frames.load((w, joint, side, 3 + i))
                        )
                    quaternion_matrix(quat, U)
                    for i in cutlass.range_constexpr(3):
                        lever[side, i] = 0.0
                        for k in cutlass.range_constexpr(3):
                            lever[side, i] += R[i, k] * cutlass.Float32(
                                joint_frames.load((w, joint, side, k))
                            )
                        point[side, i] = lever[side, i]
                        if body >= 0:
                            point[side, i] += cutlass.Float32(pose.load((w, body, i)))
                        for k in cutlass.range_constexpr(3):
                            axes[side, i, k] = 0.0
                            for h in cutlass.range_constexpr(3):
                                axes[side, i, k] += R[i, h] * U[h, k]
                d = cute.make_rmem_tensor(cute.make_layout((3,)), cutlass.Float32)
                for i in cutlass.range_constexpr(3):
                    d[i] = point[1, i] - point[0, i]
                for row in cutlass.range_constexpr(12):
                    C[row], g[row] = (0.0, 0.0)
                    for a in cutlass.range_constexpr(12):
                        jacobian[row, a] = 0.0
                kind = cutlass.Int32(cutlass.Int32(ids.load((joint, 2))))
                for i in cutlass.range_constexpr(3):
                    j, k = ((i + 1) % 3, (i + 2) % 3)
                    if kind != 2:
                        C[i] = d[i]
                        jacobian[i, i], jacobian[i, 6 + i] = (-1.0, 1.0)
                        jacobian[i, 3 + j], jacobian[i, 3 + k] = (
                            -lever[0, k],
                            lever[0, j],
                        )
                        jacobian[i, 9 + j], jacobian[i, 9 + k] = (
                            lever[1, k],
                            -lever[1, j],
                        )
                    if kind == 0 or kind == 2 or (kind == 1 and i == 2):
                        for a in cutlass.range_constexpr(3):
                            b, c = ((a + 1) % 3, (a + 2) % 3)
                            row = 3 + 3 * i + a
                            ell = cutlass.Float32(
                                cutlass.Float32(params.load((w, joint, 0)))
                            )
                            C[row] = ell * (axes[1, a, i] - axes[0, a, i])
                            jacobian[row, 3 + b], jacobian[row, 3 + c] = (
                                -ell * axes[0, c, i],
                                ell * axes[0, b, i],
                            )
                            jacobian[row, 9 + b], jacobian[row, 9 + c] = (
                                ell * axes[1, c, i],
                                -ell * axes[1, b, i],
                            )
                q[0] = 0.0
                valid[0] = 1
                if kind == 2:
                    for axis in cutlass.range_constexpr(3):
                        value = cutlass.Float32(0)
                        for i in cutlass.range_constexpr(3):
                            value += axes[0, i, axis] * d[i]
                            j, k = ((i + 1) % 3, (i + 2) % 3)
                            parent_rot = (
                                axes[0, j, axis] * d[k]
                                - axes[0, k, axis] * d[j]
                                - (
                                    lever[0, j] * axes[0, k, axis]
                                    - lever[0, k] * axes[0, j, axis]
                                )
                            )
                            child_rot = (
                                lever[1, j] * axes[0, k, axis]
                                - lever[1, k] * axes[0, j, axis]
                            )
                            if axis < 2:
                                jacobian[axis, i], jacobian[axis, 6 + i] = (
                                    -axes[0, i, axis],
                                    axes[0, i, axis],
                                )
                                jacobian[axis, 3 + i], jacobian[axis, 9 + i] = (
                                    parent_rot,
                                    child_rot,
                                )
                            else:
                                g[i], g[6 + i] = (-axes[0, i, axis], axes[0, i, axis])
                                g[3 + i], g[9 + i] = (parent_rot, child_rot)
                        if axis < 2:
                            C[axis] = value
                        else:
                            q[0] = value
                elif kind == 1:
                    x = cutlass.Float32(0)
                    y = cutlass.Float32(0)
                    for i in cutlass.range_constexpr(3):
                        x += axes[0, i, 0] * axes[1, i, 0]
                        y += axes[0, i, 1] * axes[1, i, 0]
                    square = x * x + y * y
                    if square < 1e-10:
                        valid[0] = 0
                    q[0] = cute.math.atan2(y, x)
                    for i in cutlass.range_constexpr(3):
                        j, k = ((i + 1) % 3, (i + 2) % 3)
                        gradient = (
                            x
                            * (
                                axes[1, j, 0] * axes[0, k, 1]
                                - axes[1, k, 0] * axes[0, j, 1]
                            )
                            - y
                            * (
                                axes[1, j, 0] * axes[0, k, 0]
                                - axes[1, k, 0] * axes[0, j, 0]
                            )
                        ) / max(square, 1e-10)
                        g[3 + i], g[9 + i] = (-gradient, gradient)
            dt = cutlass.Float32(
                scalars.load((w, cutlass.Int32(integers.load((0, Field.dt)))))
            )
            angle = cutlass.Float32(q[0])
            if self.spec.mode != 0 and cutlass.Int32(ids.load((joint, 2))) == 1:
                reference_index = 1
                if cutlass.const_expr(self.spec.mode == 1):
                    reference_index = 0
                reference = values.load((w, joint, reference_index))
                delta = angle - reference
                angle = reference + cute.math.atan2(
                    cute.math.sin(delta), cute.math.cos(delta)
                )
            if valid[0] == 0 and (self.spec.mode != 2 or thread == 0):
                joint_diagnostic.invalid(w)
            if cutlass.const_expr(self.spec.mode == 0):
                values.store(angle, (w, joint, 0))
                values.store(angle, (w, joint, 1))
                values.store(0.0, (w, joint, 2))
                for r in cutlass.range_constexpr(12):
                    error.store(C[r], (w, joint, r))
            elif cutlass.const_expr(self.spec.mode == 1):
                values.store(cutlass.Float32(values.load((w, joint, 0))), (w, joint, 1))
                for r in cutlass.range_constexpr(12):
                    multiplier.store(
                        cutlass.Float32(multiplier.load((w, joint, r)))
                        * cutlass.Float32(params.load((w, joint, 2))),
                        (w, joint, r),
                    )
            elif cutlass.const_expr(self.spec.mode == 2):
                for r in cutlass.range_constexpr(12):
                    weights[r] = cutlass.Float32(params.load((w, joint, 1)))
                    forces[r] = (
                        -cutlass.Float32(multiplier.load((w, joint, r)))
                        - cutlass.Float32(params.load((w, joint, 1))) * C[r]
                    )
                kp, kd = (
                    cutlass.Float32(control.load((w, joint, 3))),
                    cutlass.Float32(control.load((w, joint, 4))),
                )
                weights[12] = kp + kd / dt
                target = cutlass.Float32(control.load((w, joint, 0)))
                effort = cutlass.Float32(control.load((w, joint, 2)))
                if cutlass.const_expr(self.spec.column == 0):
                    target = cutlass.Float32(public.load((2, w, joint)))
                if cutlass.const_expr(self.spec.column == 2):
                    effort = cutlass.Float32(public.load((2, w, joint)))
                forces[12] = (
                    effort
                    - kp * (angle - target)
                    - kd
                    * (
                        (angle - cutlass.Float32(values.load((w, joint, 1)))) / dt
                        - cutlass.Float32(control.load((w, joint, 1)))
                    )
                )
                for a in cutlass.range_constexpr(width):
                    rows[12, a] = g[a]
                if thread == 0:
                    for r in cutlass.range_constexpr(13):
                        response.store(forces[r], (w, joint, r))
            elif cutlass.const_expr(self.spec.mode == 3):
                if (
                    cutlass.Int32(status.load((w, 2))) == 0
                    and diagnostic.load((w, 0)) == 0
                    and (diagnostic.load((w, 1)) == 0)
                    and (diagnostic.load((w, 2)) == 0)
                ):
                    for r in cutlass.range_constexpr(12):
                        multiplier.store(
                            multiplier.load((w, joint, r))
                            + params.load((w, joint, 1)) * C[r],
                            (w, joint, r),
                        )
            elif cutlass.const_expr(self.spec.mode == 4):
                status_active = cutlass.Int32(status.load((w, 2))) == 0
                if status_active:
                    values.store(angle, (w, joint, 0))
                    speed = (angle - cutlass.Float32(values.load((w, joint, 1)))) / dt
                    values.store(speed, (w, joint, 2))
                    if cutlass.const_expr(self.spec.column >= 0):
                        public.store(angle, (0, w, joint))
                        public.store(speed, (1, w, joint))
                        control.store(
                            public.load((2, w, joint)), (w, joint, self.spec.column)
                        )
                    for r in cutlass.range_constexpr(12):
                        error.store(C[r], (w, joint, r))
        if cutlass.const_expr(self.spec.mode == 2):
            scratch = cutlass.utils.SmemAllocator().allocate_tensor(
                cutlass.Float32,
                cute.make_layout((13 * columns + 26,)),
                byte_alignment=4,
            )
            with JointWorkspace(self.spec, scratch) as workspace:
                with workspace.produce_stage() as scratch_write:
                    if evaluate:
                        for r in cutlass.range_constexpr(13):
                            for a in cutlass.range_constexpr(width):
                                scratch_write.store(
                                    rows[r, a], r * columns + thread + a
                                )
                    if thread == 0:
                        for r in cutlass.range_constexpr(13):
                            scratch_write.store(weights[r], 13 * columns + r)
                            scratch_write.store(forces[r], 13 * columns + 13 + r)
                cute.arch.sync_threads()
                with workspace.consume_stage() as scratch_consumer:
                    scratch_read = scratch_consumer.as_read_view()
                    for work in cutlass.range(
                        cute.arch.thread_idx()[0],
                        3 * self.spec.body_dofs * self.spec.body_dofs + columns,
                        cute.arch.block_dim()[0],
                    ):
                        value = cutlass.Float32(0)
                        if work < 2 * self.spec.body_dofs * self.spec.body_dofs:
                            side = work // (self.spec.body_dofs * self.spec.body_dofs)
                            a, b = (
                                work
                                % (self.spec.body_dofs * self.spec.body_dofs)
                                // self.spec.body_dofs,
                                work % self.spec.body_dofs,
                            )
                            if a <= b:
                                for r in cutlass.range(13):
                                    value += (
                                        scratch_read.load(13 * columns + r)
                                        * scratch_read.load(
                                            r * columns
                                            + (self.spec.body_dofs * side + a)
                                        )
                                        * scratch_read.load(
                                            r * columns
                                            + (self.spec.body_dofs * side + b)
                                        )
                                    )
                                partial.store(
                                    value,
                                    (
                                        w,
                                        2 * joint + side,
                                        self.spec.body_dofs
                                        + sym_index(a, b, self.spec.body_dofs),
                                    ),
                                )
                        elif work < 3 * self.spec.body_dofs * self.spec.body_dofs:
                            at = work - 2 * self.spec.body_dofs * self.spec.body_dofs
                            a, b = (at // self.spec.body_dofs, at % self.spec.body_dofs)
                            side = cutlass.Int32(
                                cutlass.Int32(ids.load((joint, 0)))
                                > cutlass.Int32(ids.load((joint, 1)))
                            )
                            for r in cutlass.range(13):
                                value += (
                                    scratch_read.load(
                                        r * columns + (self.spec.body_dofs * side + a)
                                    )
                                    * scratch_read.load(13 * columns + r)
                                    * scratch_read.load(
                                        r * columns
                                        + (self.spec.body_dofs * (1 - side) + b)
                                    )
                                )
                            cross.store(value, (w, joint, a, b))
                        else:
                            dof = work - 3 * self.spec.body_dofs * self.spec.body_dofs
                            for r in cutlass.range(13):
                                value += scratch_read.load(
                                    r * columns + dof
                                ) * scratch_read.load(13 * columns + 13 + r)
                            partial.store(
                                value,
                                (
                                    w,
                                    2 * joint + dof // self.spec.body_dofs,
                                    dof % self.spec.body_dofs,
                                ),
                            )
