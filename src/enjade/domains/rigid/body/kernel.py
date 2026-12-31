"""Rigid body state and surface operations."""

from __future__ import annotations

from cutlass.cute import Int32
from kCuteDSL.aot import AotSpec, SymbolicTensorSpec, SymDim, aot_kernel, variants
from kCuteDSL.core import CuteKernel, GMemRead, GMemReadWrite, GMemWrite, LaunchConfig
from kCuteDSL.dsl import cute, cutlass
from kCuteDSL.types import F32, I32, CuteStreamLike, CuteTensorLike

from enjade.backend.device.components import AtomicCounts
from enjade.backend.device.spec import Addressable
from enjade.backend.math.common import sym_index
from enjade.core.fields.spec import Field
from enjade.core.layout.body_math.common import quaternion_matrix
from enjade.core.operators.body.common import advance_body, surface_point
from enjade.domains.rigid.body.common import (
    assemble_inertia,
    chunk_contact,
    chunk_plane,
    publish,
)
from enjade.domains.rigid.body.components import DiagnosticFlags
from enjade.domains.rigid.body.spec import (
    BodyBulkSpec,
    BodyChunksSpec,
    BodyPointsSpec,
    BodyStateSpec,
    InitializeSpec,
)
from enjade.domains.rigid.body.workspace import ChunkWorkspace, ReductionWorkspace


@aot_kernel("model_body_body_state")
@variants(
    BodyStateSpec(0),
    BodyStateSpec(1),
    BodyStateSpec(2),
    BodyStateSpec(3),
    BodyStateSpec(4),
)
class BodyStateKernel(CuteKernel[BodyStateSpec]):
    @classmethod
    def default_spec(cls) -> BodyStateSpec:
        return BodyStateSpec(0)

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="body_state",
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
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "prior",
                    "float32",
                    (
                        SymDim("prior0"),
                        SymDim("prior1"),
                        SymDim("prior2"),
                    ),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "anchor",
                    "float32",
                    (
                        SymDim("anchor0"),
                        SymDim("anchor1"),
                        SymDim("anchor2"),
                    ),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "trial",
                    "float32",
                    (
                        SymDim("trial0"),
                        SymDim("trial1"),
                        SymDim("trial2"),
                    ),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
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
                    "inertia",
                    "float32",
                    (
                        SymDim("inertia0"),
                        SymDim("inertia1"),
                        SymDim("inertia2"),
                    ),
                    4,
                    "write",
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
                    "force",
                    "float32",
                    (
                        SymDim("force0"),
                        SymDim("force1"),
                        SymDim("force2"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "params",
                    "float32",
                    (
                        SymDim("params0"),
                        SymDim("params1"),
                        SymDim("params2"),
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
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "mode_tensor",
                    "int32",
                    (SymDim("mode_tensor0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "factor",
                    "float32",
                    (
                        SymDim("factor0"),
                        SymDim("factor1"),
                    ),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "motion",
                    "float32",
                    (
                        SymDim("motion0"),
                        SymDim("motion1"),
                        SymDim("motion2"),
                    ),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "integers",
                    "int32",
                    (
                        SymDim("integers0"),
                        SymDim("integers1"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "scalars",
                    "float32",
                    (
                        SymDim("scalars0"),
                        SymDim("scalars1"),
                    ),
                    4,
                    "read",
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
                    "read",
                    stride_mode="dynamic_row_major",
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
                ),
                SymbolicTensorSpec(
                    "displacement",
                    "float32",
                    (
                        SymDim("displacement0"),
                        SymDim("displacement1"),
                        SymDim("displacement2"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "diagnostic",
                    "int32",
                    (
                        SymDim("diagnostic0"),
                        SymDim("diagnostic1"),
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
        committed: CuteTensorLike,
        prior: CuteTensorLike,
        anchor: CuteTensorLike,
        trial: CuteTensorLike,
        target: CuteTensorLike,
        inertia: CuteTensorLike,
        velocity: CuteTensorLike,
        force: CuteTensorLike,
        params: CuteTensorLike,
        rdot: CuteTensorLike,
        mode_tensor: CuteTensorLike,
        factor: CuteTensorLike,
        motion: CuteTensorLike,
        integers: CuteTensorLike,
        scalars: CuteTensorLike,
        status: CuteTensorLike,
        gravity: CuteTensorLike,
        displacement: CuteTensorLike,
        diagnostic: CuteTensorLike,
        stream: CuteStreamLike,
    ) -> None:
        n = cute.size(trial, mode=[0]) * cute.size(trial, mode=[1])
        if n > 0:
            committed_view: GMemReadWrite[F32] = GMemReadWrite(
                committed, alignment_bytes=4
            )
            prior_view: GMemReadWrite[F32] = GMemReadWrite(prior, alignment_bytes=4)
            anchor_view: GMemReadWrite[F32] = GMemReadWrite(anchor, alignment_bytes=4)
            trial_view: GMemReadWrite[F32] = GMemReadWrite(trial, alignment_bytes=4)
            target_view: GMemRead[F32] = GMemRead(target, alignment_bytes=4)
            inertia_view: GMemWrite[F32] = GMemWrite(inertia, alignment_bytes=4)
            velocity_view: GMemReadWrite[F32] = GMemReadWrite(
                velocity, alignment_bytes=4
            )
            force_view: GMemRead[F32] = GMemRead(force, alignment_bytes=4)
            params_view: GMemRead[F32] = GMemRead(params, alignment_bytes=4)
            rdot_view: GMemReadWrite[F32] = GMemReadWrite(rdot, alignment_bytes=4)
            mode_tensor_view: GMemRead[I32] = GMemRead(mode_tensor, alignment_bytes=4)
            factor_view: GMemReadWrite[F32] = GMemReadWrite(factor, alignment_bytes=4)
            motion_view: GMemReadWrite[F32] = GMemReadWrite(motion, alignment_bytes=4)
            integers_view: GMemRead[I32] = GMemRead(integers, alignment_bytes=4)
            scalars_view: GMemRead[F32] = GMemRead(scalars, alignment_bytes=4)
            status_view: GMemRead[I32] = GMemRead(status, alignment_bytes=4)
            gravity_view: GMemRead[F32] = GMemRead(gravity, alignment_bytes=4)
            displacement_view: GMemRead[F32] = GMemRead(displacement, alignment_bytes=4)
            diagnostic_view: GMemRead[I32] = GMemRead(diagnostic, alignment_bytes=4)
            self.kernel(
                committed_view,
                prior_view,
                anchor_view,
                trial_view,
                target_view,
                inertia_view,
                velocity_view,
                force_view,
                params_view,
                rdot_view,
                mode_tensor_view,
                factor_view,
                motion_view,
                integers_view,
                scalars_view,
                status_view,
                gravity_view,
                displacement_view,
                diagnostic_view,
                cute.size(trial, mode=[0]),
                cute.size(trial, mode=[1]),
            ).launch(grid=(cute.ceil_div(n, 32), 1, 1), block=(32, 1, 1), stream=stream)

    @cute.kernel
    def kernel(
        self,
        committed: GMemReadWrite[F32],
        prior: GMemReadWrite[F32],
        anchor: GMemReadWrite[F32],
        trial: GMemReadWrite[F32],
        target: GMemRead[F32],
        inertia: GMemWrite[F32],
        velocity: GMemReadWrite[F32],
        force: GMemRead[F32],
        params: GMemRead[F32],
        rdot: GMemReadWrite[F32],
        mode_tensor: GMemRead[I32],
        factor: GMemReadWrite[F32],
        motion: GMemReadWrite[F32],
        integers: GMemRead[I32],
        scalars: GMemRead[F32],
        status: GMemRead[I32],
        gravity: GMemRead[F32],
        displacement: GMemRead[F32],
        diagnostic: GMemRead[I32],
        trial_extent0: Int32,
        trial_extent1: Int32,
    ) -> None:
        block = cute.arch.block_idx()[0]
        worlds = trial_extent0
        bodies = trial_extent1
        for lane in cutlass.range(
            cute.arch.thread_idx()[0], 32, cute.arch.block_dim()[0]
        ):
            task = block * 32 + lane
            body, world = (task // worlds, task % worlds)
            if body < bodies:
                advance_body(
                    self.spec.mode,
                    body,
                    world,
                    committed,
                    prior,
                    anchor,
                    trial,
                    target,
                    inertia,
                    velocity,
                    force,
                    params,
                    rdot,
                    mode_tensor,
                    factor,
                    motion,
                    integers,
                    scalars,
                    status,
                    gravity,
                    displacement,
                    diagnostic,
                )


@aot_kernel("model_body_body_points")
@variants(
    BodyPointsSpec(0, 6),
    BodyPointsSpec(2, 6),
    BodyPointsSpec(0, 12),
    BodyPointsSpec(2, 12),
)
class BodyPointsKernel(CuteKernel[BodyPointsSpec]):
    @classmethod
    def default_spec(cls) -> BodyPointsSpec:
        return BodyPointsSpec(0, 6)

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="body_points",
            tensors=(
                SymbolicTensorSpec(
                    "points_tensor",
                    "float32",
                    (
                        SymDim("points_tensor0"),
                        SymDim("points_tensor1"),
                        SymDim("points_tensor2"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "pose",
                    "float32",
                    (
                        SymDim("pose0"),
                        SymDim("pose1"),
                        SymDim("pose2"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "motion_tensor",
                    "float32",
                    (
                        SymDim("motion_tensor0"),
                        SymDim("motion_tensor1"),
                        SymDim("motion_tensor2"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "curve_tensor",
                    "float32",
                    (
                        SymDim("curve_tensor0"),
                        SymDim("curve_tensor1"),
                        SymDim("curve_tensor2"),
                    ),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "integers",
                    "int32",
                    (
                        SymDim("integers0"),
                        SymDim("integers1"),
                    ),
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
                    "displacement",
                    "float32",
                    (
                        SymDim("displacement0"),
                        SymDim("displacement1"),
                        SymDim("displacement2"),
                    ),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "aligned",
                    "float32",
                    (
                        SymDim("aligned0"),
                        SymDim("aligned1"),
                        SymDim("aligned2"),
                    ),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "scalars",
                    "float32",
                    (
                        SymDim("scalars0"),
                        SymDim("scalars1"),
                    ),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "output",
                    "float32",
                    (
                        SymDim("output0"),
                        SymDim("output1"),
                        SymDim("output2"),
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
        points_tensor: CuteTensorLike,
        pose: CuteTensorLike,
        motion_tensor: CuteTensorLike,
        curve_tensor: CuteTensorLike,
        integers: CuteTensorLike,
        positions: CuteTensorLike,
        displacement: CuteTensorLike,
        aligned: CuteTensorLike,
        scalars: CuteTensorLike,
        output: CuteTensorLike,
        stream: CuteStreamLike,
    ) -> None:
        n = cute.size(points_tensor, mode=[0]) * cute.size(points_tensor, mode=[2])
        if n > 0:
            points_tensor_view: GMemRead[F32] = GMemRead(
                points_tensor, alignment_bytes=4
            )
            pose_view: GMemRead[F32] = GMemRead(pose, alignment_bytes=4)
            motion_tensor_view: GMemRead[F32] = GMemRead(
                motion_tensor, alignment_bytes=4
            )
            curve_tensor_view: GMemWrite[F32] = GMemWrite(
                curve_tensor, alignment_bytes=4
            )
            integers_view: GMemRead[I32] = GMemRead(integers, alignment_bytes=4)
            positions_view: GMemWrite[F32] = GMemWrite(positions, alignment_bytes=4)
            displacement_view: GMemWrite[F32] = GMemWrite(
                displacement, alignment_bytes=4
            )
            aligned_view: GMemWrite[F32] = GMemWrite(aligned, alignment_bytes=4)
            scalars_view: GMemWrite[F32] = GMemWrite(scalars, alignment_bytes=4)
            output_view: GMemWrite[F32] = GMemWrite(output, alignment_bytes=4)
            self.kernel(
                points_tensor_view,
                pose_view,
                motion_tensor_view,
                curve_tensor_view,
                integers_view,
                positions_view,
                displacement_view,
                aligned_view,
                scalars_view,
                output_view,
                cute.size(points_tensor, mode=[2]),
                cute.size(points_tensor, mode=[0]),
                cute.size(positions, mode=[1]),
            ).launch(
                grid=(cute.ceil_div(n, 128), 1, 1), block=(128, 1, 1), stream=stream
            )

    @cute.kernel
    def kernel(
        self,
        points_tensor: GMemRead[F32],
        pose: GMemRead[F32],
        motion_tensor: GMemRead[F32],
        curve_tensor: GMemWrite[F32],
        integers: GMemRead[I32],
        positions: GMemWrite[F32],
        displacement: GMemWrite[F32],
        aligned: GMemWrite[F32],
        scalars: GMemWrite[F32],
        output: GMemWrite[F32],
        points_tensor_extent2: Int32,
        points_tensor_extent0: Int32,
        positions_extent1: Int32,
    ) -> None:
        block = cute.arch.block_idx()[0]
        worlds = points_tensor_extent2
        lane = cute.arch.thread_idx()[0]
        task = block * 128 + lane
        point, world = (task // worlds, task % worlds)
        if point < points_tensor_extent0:
            surface_point(
                self.spec.phase,
                self.spec.body_dofs,
                point,
                world,
                points_tensor,
                pose,
                motion_tensor,
                curve_tensor,
                integers,
                positions,
                displacement,
                aligned,
                scalars,
                output,
                positions_extent1,
                points_tensor_extent0,
            )


@aot_kernel("model_body_initialize_6d")
class Initialize6DKernel(CuteKernel[InitializeSpec]):
    @classmethod
    def default_spec(cls) -> InitializeSpec:
        return InitializeSpec()

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="initialize_6d",
            tensors=(
                SymbolicTensorSpec(
                    "pose",
                    "float32",
                    (
                        SymDim("pose0"),
                        SymDim("pose1"),
                        SymDim("pose2"),
                    ),
                    4,
                    "read",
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
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "ranges",
                    "int32",
                    (SymDim("ranges0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "chunks",
                    "int32",
                    (
                        SymDim("chunks0"),
                        SymDim("chunks1"),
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
        return LaunchConfig(grid=((n + 31) // 32, 1, 1), block=(32, 1, 1))

    @cute.jit
    def launch(
        self,
        pose: CuteTensorLike,
        angular: CuteTensorLike,
        rdot: CuteTensorLike,
        ranges: CuteTensorLike,
        chunks: CuteTensorLike,
        stream: CuteStreamLike,
    ) -> None:
        n = cute.size(pose, mode=[0]) * cute.size(pose, mode=[1])
        if n > 0:
            pose_view: GMemRead[F32] = GMemRead(pose, alignment_bytes=4)
            angular_view: GMemRead[F32] = GMemRead(angular, alignment_bytes=4)
            rdot_view: GMemWrite[F32] = GMemWrite(rdot, alignment_bytes=4)
            ranges_view: GMemRead[I32] = GMemRead(ranges, alignment_bytes=4)
            chunks_view: GMemWrite[I32] = GMemWrite(chunks, alignment_bytes=4)
            self.kernel(
                pose_view, angular_view, rdot_view, ranges_view, chunks_view
            ).launch(
                grid=(cute.size(pose, mode=[1]), cute.size(pose, mode=[0]), 1),
                block=(32, 1, 1),
                stream=stream,
            )

    @cute.kernel
    def kernel(
        self,
        pose: GMemRead[F32],
        angular: GMemRead[F32],
        rdot: GMemWrite[F32],
        ranges: GMemRead[I32],
        chunks: GMemWrite[I32],
    ) -> None:
        body, world = cute.arch.block_idx()[0:2]
        for lane in cutlass.range(
            cute.arch.thread_idx()[0], 32, cute.arch.block_dim()[0]
        ):
            if lane == 0:
                q = cute.make_rmem_tensor(cute.make_layout((4,)), cutlass.Float32)
                r = cute.make_rmem_tensor(
                    cute.make_ordered_layout((3, 3), order=(1, 0)), cutlass.Float32
                )
                for k in cutlass.range_constexpr(4):
                    q[k] = pose.load((world, body, k + 3))
                quaternion_matrix(q, r)
                for index in cutlass.range_constexpr(9):
                    i, j = (index // 3, index % 3)
                    k, h = ((i + 1) % 3, (i + 2) % 3)
                    rdot.store(
                        cutlass.Float32(
                            -cutlass.Float32(angular.load((world, body, h))) * r[k, j]
                            + cutlass.Float32(angular.load((world, body, k))) * r[h, j]
                        ),
                        (world, body, i, j),
                    )
            for index in cutlass.range(
                cutlass.Int32(ranges.load(body)) + lane,
                cutlass.Int32(ranges.load(body + 1)),
                32,
            ):
                chunks.store(body, (index, 0))
                chunks.store(index, (index, 1))


@aot_kernel("model_body_body_bulk")
@variants(BodyBulkSpec(False), BodyBulkSpec(True))
class BodyBulkKernel(CuteKernel[BodyBulkSpec]):
    @classmethod
    def default_spec(cls) -> BodyBulkSpec:
        return BodyBulkSpec(False)

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="body_bulk",
            tensors=(
                SymbolicTensorSpec(
                    "mode",
                    "int32",
                    (SymDim("mode0"),),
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
                    "integers",
                    "int32",
                    (SymDim("integers0"), SymDim("integers1")),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "trial",
                    "float32",
                    (SymDim("trial0"), SymDim("trial1"), SymDim("trial2")),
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
                    "mass_matrix",
                    "float32",
                    (
                        SymDim("mass_matrix0"),
                        SymDim("mass_matrix1"),
                        SymDim("mass_matrix2"),
                    ),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "inertia",
                    "float32",
                    (SymDim("inertia0"), SymDim("inertia1"), SymDim("inertia2")),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "joint_offsets",
                    "int32",
                    (SymDim("joint_offsets0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                    optional=True,
                    enabled=self.spec.has_joints,
                ),
                SymbolicTensorSpec(
                    "joint_partial",
                    "float32",
                    (
                        SymDim("joint_partial0"),
                        SymDim("joint_partial1"),
                        SymDim("joint_partial2"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                    optional=True,
                    enabled=self.spec.has_joints,
                ),
                SymbolicTensorSpec(
                    "joint_entries",
                    "int32",
                    (SymDim("joint_entries0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                    optional=True,
                    enabled=self.spec.has_joints,
                ),
                SymbolicTensorSpec(
                    "bulk_diagonal",
                    "float32",
                    (SymDim("bulk_diagonal0"), SymDim("bulk_diagonal1")),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "displacement",
                    "float32",
                    (
                        SymDim("displacement0"),
                        SymDim("displacement1"),
                        SymDim("displacement2"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "diagnostic",
                    "int32",
                    (SymDim("diagnostic0"), SymDim("diagnostic1")),
                    4,
                    "write",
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
        mode: CuteTensorLike,
        scalars: CuteTensorLike,
        integers: CuteTensorLike,
        trial: CuteTensorLike,
        params: CuteTensorLike,
        mass_matrix: CuteTensorLike,
        inertia: CuteTensorLike,
        joint_offsets: CuteTensorLike | None,
        joint_partial: CuteTensorLike | None,
        joint_entries: CuteTensorLike | None,
        bulk_diagonal: CuteTensorLike,
        displacement: CuteTensorLike,
        diagnostic: Addressable,
        stream: CuteStreamLike,
    ) -> None:
        n = cute.size(mode, mode=[0])
        worlds = cute.size(trial, mode=[0])
        if n > 0 and worlds > 0:
            mode_view: GMemRead[I32] = GMemRead(mode, alignment_bytes=4)
            scalars_view: GMemRead[F32] = GMemRead(scalars, alignment_bytes=4)
            integers_view: GMemRead[I32] = GMemRead(integers, alignment_bytes=4)
            trial_view: GMemRead[F32] = GMemRead(trial, alignment_bytes=4)
            params_view: GMemRead[F32] = GMemRead(params, alignment_bytes=4)
            mass_matrix_view: GMemWrite[F32] = GMemWrite(mass_matrix, alignment_bytes=4)
            inertia_view: GMemRead[F32] = GMemRead(inertia, alignment_bytes=4)
            joint_offsets_view: GMemRead[I32] | None = (
                GMemRead(joint_offsets, alignment_bytes=4)
                if joint_offsets is not None
                else None
            )
            joint_partial_view: GMemRead[F32] | None = (
                GMemRead(joint_partial, alignment_bytes=4)
                if joint_partial is not None
                else None
            )
            joint_entries_view: GMemRead[I32] | None = (
                GMemRead(joint_entries, alignment_bytes=4)
                if joint_entries is not None
                else None
            )
            diagnostic_view: GMemWrite[I32] = GMemWrite(
                DiagnosticFlags(
                    self.spec,
                    diagnostic.iterator,
                    cute.get(diagnostic.stride, mode=[0]),
                ),
                alignment_bytes=4,
            )
            bulk_diagonal_view: GMemWrite[F32] = GMemWrite(
                bulk_diagonal, alignment_bytes=4
            )
            displacement_view: GMemRead[F32] = GMemRead(displacement, alignment_bytes=4)
            if cutlass.const_expr(self.spec.has_joints):
                assert (
                    joint_offsets_view is not None
                    and joint_partial_view is not None
                    and (joint_entries_view is not None)
                )
                self.kernel_joints(
                    mode_view,
                    scalars_view,
                    integers_view,
                    trial_view,
                    params_view,
                    mass_matrix_view,
                    inertia_view,
                    joint_offsets_view,
                    joint_partial_view,
                    joint_entries_view,
                    diagnostic_view,
                    bulk_diagonal_view,
                    displacement_view,
                    cute.size(mode, mode=[0]),
                    cute.size(displacement, mode=[0]),
                ).launch(
                    grid=(cute.ceil_div(n, 32), worlds, 1),
                    block=(32, 1, 1),
                    stream=stream,
                )
            else:
                self.kernel(
                    mode_view,
                    scalars_view,
                    integers_view,
                    trial_view,
                    params_view,
                    mass_matrix_view,
                    inertia_view,
                    diagnostic_view,
                    bulk_diagonal_view,
                    displacement_view,
                    cute.size(mode, mode=[0]),
                    cute.size(displacement, mode=[0]),
                ).launch(
                    grid=(cute.ceil_div(n, 32), worlds, 1),
                    block=(32, 1, 1),
                    stream=stream,
                )

    @cute.kernel
    def kernel(
        self,
        mode: GMemRead[I32],
        scalars: GMemRead[F32],
        integers: GMemRead[I32],
        trial: GMemRead[F32],
        params: GMemRead[F32],
        mass_matrix: GMemWrite[F32],
        inertia: GMemRead[F32],
        diagnostic: GMemWrite[I32],
        bulk_diagonal: GMemWrite[F32],
        displacement: GMemRead[F32],
        mode_extent0: Int32,
        displacement_extent0: Int32,
    ) -> None:
        block, w = cute.arch.block_idx()[0:2]
        body = block * 32 + cute.arch.thread_idx()[0]
        if body < mode_extent0:
            h = cute.make_rmem_tensor(
                cute.make_ordered_layout((6, 6), order=(1, 0)), cutlass.Float32
            )
            f = cute.make_rmem_tensor(cute.make_layout((6,)), cutlass.Float32)
            assemble_inertia(
                body, w, h, f, scalars, integers, trial, params, mass_matrix, inertia
            )
            for a in cutlass.range_constexpr(6):
                value = cutlass.Float32(0.0)
                if cutlass.Int32(mode.load(body)) == 0:
                    value = h[a, a]
                    if value <= 0 or not cute.math.isfinite(value):
                        diagnostic.store(cutlass.Int32(1), w)
                bulk_diagonal.store(
                    value,
                    (w, 3 * (displacement_extent0 - 2 * mode_extent0) + 6 * body + a),
                )

    @cute.kernel
    def kernel_joints(
        self,
        mode: GMemRead[I32],
        scalars: GMemRead[F32],
        integers: GMemRead[I32],
        trial: GMemRead[F32],
        params: GMemRead[F32],
        mass_matrix: GMemWrite[F32],
        inertia: GMemRead[F32],
        joint_offsets: GMemRead[I32],
        joint_partial: GMemRead[F32],
        joint_entries: GMemRead[I32],
        diagnostic: GMemWrite[I32],
        bulk_diagonal: GMemWrite[F32],
        displacement: GMemRead[F32],
        mode_extent0: Int32,
        displacement_extent0: Int32,
    ) -> None:
        block, w = cute.arch.block_idx()[0:2]
        body = block * 32 + cute.arch.thread_idx()[0]
        if body < mode_extent0:
            h = cute.make_rmem_tensor(
                cute.make_ordered_layout((6, 6), order=(1, 0)), cutlass.Float32
            )
            f = cute.make_rmem_tensor(cute.make_layout((6,)), cutlass.Float32)
            assemble_inertia(
                body, w, h, f, scalars, integers, trial, params, mass_matrix, inertia
            )
            for a in cutlass.range_constexpr(6):
                value = cutlass.Float32(0.0)
                if cutlass.Int32(mode.load(body)) == 0:
                    value = h[a, a]
                    for at in cutlass.range(
                        cutlass.Int32(joint_offsets.load(body)),
                        cutlass.Int32(joint_offsets.load(body + 1)),
                        1,
                    ):
                        value += cutlass.Float32(
                            joint_partial.load(
                                (
                                    w,
                                    cutlass.Int32(joint_entries.load(at)),
                                    6 + sym_index(a, a, 6),
                                )
                            )
                        )
                    if value <= 0 or not cute.math.isfinite(value):
                        diagnostic.store(cutlass.Int32(1), w)
                bulk_diagonal.store(
                    value,
                    (w, 3 * (displacement_extent0 - 2 * mode_extent0) + 6 * body + a),
                )


@aot_kernel("model_body_body_reduce")
@variants(BodyBulkSpec(False), BodyBulkSpec(True))
class BodyReduceKernel(CuteKernel[BodyBulkSpec]):
    @classmethod
    def default_spec(cls) -> BodyBulkSpec:
        return BodyBulkSpec(False)

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="body_reduce",
            tensors=(
                SymbolicTensorSpec(
                    "scalars",
                    "float32",
                    (
                        SymDim("scalars0"),
                        SymDim("scalars1"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "integers",
                    "int32",
                    (
                        SymDim("integers0"),
                        SymDim("integers1"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "trial",
                    "float32",
                    (
                        SymDim("trial0"),
                        SymDim("trial1"),
                        SymDim("trial2"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "params",
                    "float32",
                    (
                        SymDim("params0"),
                        SymDim("params1"),
                        SymDim("params2"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "mass_matrix",
                    "float32",
                    (
                        SymDim("mass_matrix0"),
                        SymDim("mass_matrix1"),
                        SymDim("mass_matrix2"),
                    ),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "inertia",
                    "float32",
                    (
                        SymDim("inertia0"),
                        SymDim("inertia1"),
                        SymDim("inertia2"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "ranges",
                    "int32",
                    (SymDim("ranges0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "partial",
                    "float32",
                    (
                        SymDim("partial0"),
                        SymDim("partial1"),
                        SymDim("partial2"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "joint_offsets",
                    "int32",
                    (SymDim("joint_offsets0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                    optional=True,
                    enabled=self.spec.has_joints,
                ),
                SymbolicTensorSpec(
                    "joint_partial",
                    "float32",
                    (
                        SymDim("joint_partial0"),
                        SymDim("joint_partial1"),
                        SymDim("joint_partial2"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                    optional=True,
                    enabled=self.spec.has_joints,
                ),
                SymbolicTensorSpec(
                    "joint_entries",
                    "int32",
                    (SymDim("joint_entries0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                    optional=True,
                    enabled=self.spec.has_joints,
                ),
                SymbolicTensorSpec(
                    "displacement",
                    "float32",
                    (
                        SymDim("displacement0"),
                        SymDim("displacement1"),
                        SymDim("displacement2"),
                    ),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "mode",
                    "int32",
                    (SymDim("mode0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "inverse",
                    "float32",
                    (
                        SymDim("inverse0"),
                        SymDim("inverse1"),
                        SymDim("inverse2"),
                        SymDim("inverse3"),
                    ),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "residual",
                    "float32",
                    (
                        SymDim("residual0"),
                        SymDim("residual1"),
                        SymDim("residual2"),
                    ),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "diagnostic",
                    "int32",
                    (
                        SymDim("diagnostic0"),
                        SymDim("diagnostic1"),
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
        return LaunchConfig(grid=(n, 1, 1), block=(64, 1, 1), smem_bytes=168)

    @cute.jit
    def launch(
        self,
        scalars: CuteTensorLike,
        integers: CuteTensorLike,
        trial: CuteTensorLike,
        params: CuteTensorLike,
        mass_matrix: CuteTensorLike,
        inertia: CuteTensorLike,
        ranges: CuteTensorLike,
        partial: CuteTensorLike,
        joint_offsets: CuteTensorLike | None,
        joint_partial: CuteTensorLike | None,
        joint_entries: CuteTensorLike | None,
        displacement: CuteTensorLike,
        mode: CuteTensorLike,
        inverse: CuteTensorLike,
        residual: CuteTensorLike,
        diagnostic: Addressable,
        stream: CuteStreamLike,
    ) -> None:
        n = cute.size(mode, mode=[0])
        worlds = cute.size(trial, mode=[0])
        if n > 0 and worlds > 0:
            scalars_view: GMemRead[F32] = GMemRead(scalars, alignment_bytes=4)
            integers_view: GMemRead[I32] = GMemRead(integers, alignment_bytes=4)
            trial_view: GMemRead[F32] = GMemRead(trial, alignment_bytes=4)
            params_view: GMemRead[F32] = GMemRead(params, alignment_bytes=4)
            mass_matrix_view: GMemWrite[F32] = GMemWrite(mass_matrix, alignment_bytes=4)
            inertia_view: GMemRead[F32] = GMemRead(inertia, alignment_bytes=4)
            ranges_view: GMemRead[I32] = GMemRead(ranges, alignment_bytes=4)
            partial_view: GMemRead[F32] = GMemRead(partial, alignment_bytes=4)
            joint_offsets_view: GMemRead[I32] | None = (
                GMemRead(joint_offsets, alignment_bytes=4)
                if joint_offsets is not None
                else None
            )
            joint_partial_view: GMemRead[F32] | None = (
                GMemRead(joint_partial, alignment_bytes=4)
                if joint_partial is not None
                else None
            )
            joint_entries_view: GMemRead[I32] | None = (
                GMemRead(joint_entries, alignment_bytes=4)
                if joint_entries is not None
                else None
            )
            displacement_view: GMemWrite[F32] = GMemWrite(
                displacement, alignment_bytes=4
            )
            mode_view: GMemRead[I32] = GMemRead(mode, alignment_bytes=4)
            inverse_view: GMemWrite[F32] = GMemWrite(inverse, alignment_bytes=4)
            residual_view: GMemWrite[F32] = GMemWrite(residual, alignment_bytes=4)
            diagnostic_view: GMemWrite[I32] = GMemWrite(
                AtomicCounts(
                    self.spec,
                    diagnostic.iterator,
                    cute.get(diagnostic.stride, mode=[0]),
                ),
                alignment_bytes=4,
            )
            if cutlass.const_expr(self.spec.has_joints):
                assert (
                    joint_offsets_view is not None
                    and joint_partial_view is not None
                    and joint_entries_view is not None
                )
                self.kernel_joints(
                    scalars_view,
                    integers_view,
                    trial_view,
                    params_view,
                    mass_matrix_view,
                    inertia_view,
                    ranges_view,
                    partial_view,
                    joint_offsets_view,
                    joint_partial_view,
                    joint_entries_view,
                    displacement_view,
                    mode_view,
                    inverse_view,
                    residual_view,
                    diagnostic_view,
                    cute.size(displacement, mode=[0]),
                    n,
                ).launch(grid=(n, worlds, 1), block=(64, 1, 1), smem=168, stream=stream)
            else:
                self.kernel(
                    scalars_view,
                    integers_view,
                    trial_view,
                    params_view,
                    mass_matrix_view,
                    inertia_view,
                    ranges_view,
                    partial_view,
                    displacement_view,
                    mode_view,
                    inverse_view,
                    residual_view,
                    diagnostic_view,
                    cute.size(displacement, mode=[0]),
                    n,
                ).launch(grid=(n, worlds, 1), block=(64, 1, 1), smem=168, stream=stream)

    @cute.kernel
    def kernel(
        self,
        scalars: GMemRead[F32],
        integers: GMemRead[I32],
        trial: GMemRead[F32],
        params: GMemRead[F32],
        mass_matrix: GMemWrite[F32],
        inertia: GMemRead[F32],
        ranges: GMemRead[I32],
        partial: GMemRead[F32],
        displacement: GMemWrite[F32],
        mode: GMemRead[I32],
        inverse: GMemWrite[F32],
        residual: GMemWrite[F32],
        diagnostic: GMemWrite[I32],
        displacement_count: Int32,
        body_count: Int32,
    ) -> None:

        body, w = cute.arch.block_idx()[0:2]
        scratch = cutlass.utils.SmemAllocator().allocate_tensor(
            cutlass.Float32, cute.make_layout((42,)), 4
        )
        lane = cute.arch.thread_idx()[0]
        h = cute.make_rmem_tensor(
            cute.make_ordered_layout((6, 6), order=(1, 0)), cutlass.Float32
        )
        f = cute.make_rmem_tensor(cute.make_layout((6,)), cutlass.Float32)
        with ReductionWorkspace(self.spec, scratch) as workspace:
            with workspace.produce_stage() as dst:
                if lane == 0:
                    assemble_inertia(
                        body,
                        w,
                        h,
                        f,
                        scalars,
                        integers,
                        trial,
                        params,
                        mass_matrix,
                        inertia,
                    )
                    for a in cutlass.range_constexpr(6):
                        dst.store(f[a], a)
                        for b in cutlass.range_constexpr(6):
                            dst.store(h[a, b], 6 + 6 * a + b)
            cute.arch.sync_threads()
            value = cutlass.Float32(0)
            with workspace.consume_stage() as src:
                if lane < 42:
                    channel = (
                        lane
                        if lane < 6
                        else 6 + sym_index((lane - 6) // 6, (lane - 6) % 6, 6)
                    )
                    value = cutlass.Float32(src.as_read_view().load(lane))
                    for idx in cutlass.range(
                        cutlass.Int32(ranges.load(body + 1))
                        - cutlass.Int32(ranges.load(body))
                    ):
                        value += partial.load(
                            (w, cutlass.Int32(ranges.load(body)) + idx, channel)
                        )

            with workspace.produce_stage() as dst:
                if lane < 42:
                    dst.store(value, lane)
            cute.arch.sync_threads()
            with workspace.consume_stage() as src:
                if lane == 0:
                    for a in cutlass.range_constexpr(6):
                        f[a] = src.as_read_view().load(a)
                        for b in cutlass.range_constexpr(6):
                            h[a, b] = src.as_read_view().load(6 + 6 * a + b)
                    publish(
                        body,
                        w,
                        h,
                        f,
                        displacement,
                        mode,
                        diagnostic,
                        inverse,
                        residual,
                        displacement_count,
                        body_count,
                    )

    @cute.kernel
    def kernel_joints(
        self,
        scalars: GMemRead[F32],
        integers: GMemRead[I32],
        trial: GMemRead[F32],
        params: GMemRead[F32],
        mass_matrix: GMemWrite[F32],
        inertia: GMemRead[F32],
        ranges: GMemRead[I32],
        partial: GMemRead[F32],
        joint_offsets: GMemRead[I32],
        joint_partial: GMemRead[F32],
        joint_entries: GMemRead[I32],
        displacement: GMemWrite[F32],
        mode: GMemRead[I32],
        inverse: GMemWrite[F32],
        residual: GMemWrite[F32],
        diagnostic: GMemWrite[I32],
        displacement_count: Int32,
        body_count: Int32,
    ) -> None:

        body, w = cute.arch.block_idx()[0:2]
        scratch = cutlass.utils.SmemAllocator().allocate_tensor(
            cutlass.Float32, cute.make_layout((42,)), 4
        )
        lane = cute.arch.thread_idx()[0]
        h = cute.make_rmem_tensor(
            cute.make_ordered_layout((6, 6), order=(1, 0)), cutlass.Float32
        )
        f = cute.make_rmem_tensor(cute.make_layout((6,)), cutlass.Float32)
        with ReductionWorkspace(self.spec, scratch) as workspace:
            with workspace.produce_stage() as dst:
                if lane == 0:
                    assemble_inertia(
                        body,
                        w,
                        h,
                        f,
                        scalars,
                        integers,
                        trial,
                        params,
                        mass_matrix,
                        inertia,
                    )
                    for a in cutlass.range_constexpr(6):
                        dst.store(f[a], a)
                        for b in cutlass.range_constexpr(6):
                            dst.store(h[a, b], 6 + 6 * a + b)
            cute.arch.sync_threads()
            value = cutlass.Float32(0)
            with workspace.consume_stage() as src:
                if lane < 42:
                    channel = (
                        lane
                        if lane < 6
                        else 6 + sym_index((lane - 6) // 6, (lane - 6) % 6, 6)
                    )
                    value = cutlass.Float32(src.as_read_view().load(lane))
                    for idx in cutlass.range(
                        cutlass.Int32(ranges.load(body + 1))
                        - cutlass.Int32(ranges.load(body))
                    ):
                        value += partial.load(
                            (w, cutlass.Int32(ranges.load(body)) + idx, channel)
                        )
                    for idx in cutlass.range(
                        cutlass.Int32(joint_offsets.load(body + 1))
                        - cutlass.Int32(joint_offsets.load(body))
                    ):
                        value += joint_partial.load(
                            (
                                w,
                                joint_entries.load(
                                    cutlass.Int32(joint_offsets.load(body)) + idx
                                ),
                                channel,
                            )
                        )
            with workspace.produce_stage() as dst:
                if lane < 42:
                    dst.store(value, lane)
            cute.arch.sync_threads()
            with workspace.consume_stage() as src:
                if lane == 0:
                    for a in cutlass.range_constexpr(6):
                        f[a] = src.as_read_view().load(a)
                        for b in cutlass.range_constexpr(6):
                            h[a, b] = src.as_read_view().load(6 + 6 * a + b)
                    publish(
                        body,
                        w,
                        h,
                        f,
                        displacement,
                        mode,
                        diagnostic,
                        inverse,
                        residual,
                        displacement_count,
                        body_count,
                    )


@aot_kernel("model_body_body_chunks")
@variants(
    BodyChunksSpec(False, 6),
    BodyChunksSpec(True, 6),
    BodyChunksSpec(False, 12),
    BodyChunksSpec(True, 12),
)
class BodyChunksKernel(CuteKernel[BodyChunksSpec]):
    @classmethod
    def default_spec(cls) -> BodyChunksSpec:
        return BodyChunksSpec(False, 6)

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="body_chunks",
            tensors=(
                SymbolicTensorSpec(
                    "ids",
                    "int32",
                    (
                        SymDim("ids0"),
                        SymDim("ids1"),
                        SymDim("ids2"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "weights",
                    "float32",
                    (
                        SymDim("weights0"),
                        SymDim("weights1"),
                        SymDim("weights2"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "contact_data",
                    "float32",
                    (
                        SymDim("contact_data0"),
                        SymDim("contact_data1"),
                        SymDim("contact_data2"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "inputs",
                    "float32",
                    (
                        SymDim("inputs0"),
                        SymDim("inputs1"),
                        SymDim("inputs2"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "sources",
                    "int32",
                    (
                        SymDim("sources0"),
                        SymDim("sources1"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "integers",
                    "int32",
                    (
                        SymDim("integers0"),
                        SymDim("integers1"),
                    ),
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
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "trial",
                    "float32",
                    (
                        SymDim("trial0"),
                        SymDim("trial1"),
                        SymDim("trial2"),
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
                    "scalars",
                    "float32",
                    (
                        SymDim("scalars0"),
                        SymDim("scalars1"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "plane_tangent",
                    "float32",
                    (
                        SymDim("plane_tangent0"),
                        SymDim("plane_tangent1"),
                        SymDim("plane_tangent2"),
                    ),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "prior",
                    "float32",
                    (
                        SymDim("prior0"),
                        SymDim("prior1"),
                        SymDim("prior2"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "plane_table",
                    "float32",
                    (
                        SymDim("plane_table0"),
                        SymDim("plane_table1"),
                        SymDim("plane_table2"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "plane_active",
                    "int32",
                    (
                        SymDim("plane_active0"),
                        SymDim("plane_active1"),
                        SymDim("plane_active2"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "plane_state",
                    "float32",
                    (
                        SymDim("plane_state0"),
                        SymDim("plane_state1"),
                        SymDim("plane_state2"),
                        SymDim("plane_state3"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "plane_compliance",
                    "float32",
                    (
                        SymDim("plane_compliance0"),
                        SymDim("plane_compliance1"),
                        SymDim("plane_compliance2"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "plane_tangent_compliance",
                    "float32",
                    (
                        SymDim("plane_tangent_compliance0"),
                        SymDim("plane_tangent_compliance1"),
                        SymDim("plane_tangent_compliance2"),
                        SymDim("plane_tangent_compliance3"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "chunks",
                    "int32",
                    (
                        SymDim("chunks0"),
                        SymDim("chunks1"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "ends",
                    "int32",
                    (
                        SymDim("ends0"),
                        SymDim("ends1"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "partial",
                    "float32",
                    (
                        SymDim("partial0"),
                        SymDim("partial1"),
                        SymDim("partial2"),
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
        return LaunchConfig(
            grid=(n, 1, 1),
            block=(32, 1, 1),
            smem_bytes=(72 if self.spec.body_dofs == 12 else 27) * 4,
        )

    @cute.jit
    def launch(
        self,
        ids: CuteTensorLike,
        weights: CuteTensorLike,
        contact_data: CuteTensorLike,
        inputs: CuteTensorLike,
        sources: CuteTensorLike,
        integers: CuteTensorLike,
        positions: CuteTensorLike,
        trial: CuteTensorLike,
        points: CuteTensorLike,
        scalars: CuteTensorLike,
        plane_tangent: CuteTensorLike,
        prior: CuteTensorLike,
        plane_table: CuteTensorLike,
        plane_active: CuteTensorLike,
        plane_state: CuteTensorLike,
        plane_compliance: CuteTensorLike,
        plane_tangent_compliance: CuteTensorLike,
        chunks: CuteTensorLike,
        ends: CuteTensorLike,
        partial: CuteTensorLike,
        stream: CuteStreamLike,
    ) -> None:
        n = cute.size(chunks, mode=[0])
        worlds = cute.size(trial, mode=[0])
        if n > 0 and worlds > 0:
            ids_view: GMemRead[I32] = GMemRead(ids, alignment_bytes=4)
            weights_view: GMemRead[F32] = GMemRead(weights, alignment_bytes=4)
            contact_data_view: GMemRead[F32] = GMemRead(contact_data, alignment_bytes=4)
            inputs_view: GMemRead[F32] = GMemRead(inputs, alignment_bytes=4)
            sources_view: GMemRead[I32] = GMemRead(sources, alignment_bytes=4)
            integers_view: GMemRead[I32] = GMemRead(integers, alignment_bytes=4)
            positions_view: GMemRead[F32] = GMemRead(positions, alignment_bytes=4)
            trial_view: GMemRead[F32] = GMemRead(trial, alignment_bytes=4)
            points_view: GMemRead[F32] = GMemRead(points, alignment_bytes=4)
            scalars_view: GMemRead[F32] = GMemRead(scalars, alignment_bytes=4)
            plane_tangent_view: GMemWrite[F32] = GMemWrite(
                plane_tangent, alignment_bytes=4
            )
            prior_view: GMemRead[F32] = GMemRead(prior, alignment_bytes=4)
            plane_table_view: GMemRead[F32] = GMemRead(plane_table, alignment_bytes=4)
            plane_active_view: GMemRead[I32] = GMemRead(plane_active, alignment_bytes=4)
            plane_state_view: GMemRead[F32] = GMemRead(plane_state, alignment_bytes=4)
            plane_compliance_view: GMemRead[F32] = GMemRead(
                plane_compliance, alignment_bytes=4
            )
            plane_tangent_compliance_view: GMemRead[F32] = GMemRead(
                plane_tangent_compliance, alignment_bytes=4
            )
            chunks_view: GMemRead[I32] = GMemRead(chunks, alignment_bytes=4)
            ends_view: GMemRead[I32] = GMemRead(ends, alignment_bytes=4)
            partial_view: GMemWrite[F32] = GMemWrite(partial, alignment_bytes=4)
            self.kernel(
                ids_view,
                weights_view,
                contact_data_view,
                inputs_view,
                sources_view,
                integers_view,
                positions_view,
                trial_view,
                points_view,
                scalars_view,
                plane_tangent_view,
                prior_view,
                plane_table_view,
                plane_active_view,
                plane_state_view,
                plane_compliance_view,
                plane_tangent_compliance_view,
                chunks_view,
                ends_view,
                partial_view,
                cute.size(positions, mode=[1]),
                cute.size(points, mode=[0]),
                cute.size(contact_data, mode=[1]),
                cute.size(trial, mode=[2]),
                cute.size(prior, mode=[2]),
                cute.size(plane_table, mode=[1]),
            ).launch(
                grid=(n, worlds, 1),
                block=(32, 1, 1),
                smem=(72 if self.spec.body_dofs == 12 else 27) * 4,
                min_blocks_per_mp=16,
                stream=stream,
            )

    @cute.kernel
    def kernel(
        self,
        ids: GMemRead[I32],
        weights: GMemRead[F32],
        contact_data: GMemRead[F32],
        inputs: GMemRead[F32],
        sources: GMemRead[I32],
        integers: GMemRead[I32],
        positions: GMemRead[F32],
        trial: GMemRead[F32],
        points: GMemRead[F32],
        scalars: GMemRead[F32],
        plane_tangent: GMemWrite[F32],
        prior: GMemRead[F32],
        plane_table: GMemRead[F32],
        plane_active: GMemRead[I32],
        plane_state: GMemRead[F32],
        plane_compliance: GMemRead[F32],
        plane_tangent_compliance: GMemRead[F32],
        chunks: GMemRead[I32],
        ends: GMemRead[I32],
        partial: GMemWrite[F32],
        positions_count: Int32,
        points_count: Int32,
        contact_data_extent: Int32,
        trial_extent: Int32,
        prior_extent: Int32,
        plane_count: Int32,
    ) -> None:

        threads = 32
        body_dofs = self.spec.body_dofs
        channels = body_dofs * (body_dofs + 3) // 2
        chunk, w = cute.arch.block_idx()[0:2]
        reduced_channels = 72 if body_dofs == 12 else channels
        scratch = cutlass.utils.SmemAllocator().allocate_tensor(
            cutlass.Float32, cute.make_layout((reduced_channels,)), 4
        )
        lane = cute.arch.thread_idx()[0]
        body = cutlass.Int32(chunks.load((chunk, 0)))
        slot = cutlass.Int32(chunks.load((chunk, 1)))
        vertex = cutlass.Int32(integers.load((w, Field.soft_vertex_count))) + slot
        accum = cute.make_rmem_tensor(
            cute.make_layout((reduced_channels,)), cutlass.Float32
        )
        for i in cutlass.range_constexpr(reduced_channels):
            accum[i] = 0.0
        lo = cutlass.Int32(
            integers.load(
                (w, cutlass.Int32(integers.load((0, Field.contact_offsets))) + vertex)
            )
        )
        hi = cutlass.Int32(ends.load((w, vertex)))
        has_mesh = hi > lo
        for idx in cutlass.range(cute.ceil_div(hi - lo, threads)):
            pos = lo + idx * threads + lane
            if pos < hi:
                chunk_contact(
                    body,
                    w,
                    pos,
                    accum,
                    self.spec.analytic,
                    body_dofs,
                    ids,
                    weights,
                    contact_data,
                    inputs,
                    sources,
                    integers,
                    positions,
                    trial,
                    points,
                    positions_count,
                    points_count,
                    contact_data_extent,
                    trial_extent,
                )
        if plane_count > 0 and lane == 0:
            chunk_plane(
                vertex,
                body,
                w,
                accum,
                self.spec.analytic,
                body_dofs,
                integers,
                positions,
                trial,
                points,
                scalars,
                plane_tangent,
                prior,
                plane_table,
                plane_active,
                plane_state,
                plane_compliance,
                plane_tangent_compliance,
                plane_count,
                trial_extent,
                prior_extent,
            )
        with ChunkWorkspace(self.spec, scratch) as workspace:
            with workspace.produce_stage() as dst:
                if has_mesh:
                    for i in cutlass.range_constexpr(reduced_channels):
                        value = cutlass.Float32(accum[i])
                        for level in cutlass.range_constexpr(5):
                            value += cute.arch.shuffle_sync_bfly(value, 16 >> level)
                        if lane == 0:
                            dst.store(value, i)
                elif lane == 0:
                    for i in cutlass.range_constexpr(reduced_channels):
                        dst.store(accum[i], i)
            cute.arch.sync_warp()
            with workspace.consume_stage() as src:
                if body_dofs == 12:
                    for i in cutlass.range(
                        cute.arch.thread_idx()[0], 12, cute.arch.block_dim()[0]
                    ):
                        partial.store(src.as_read_view().load(i), (w, chunk, i))
                    for index in cutlass.range(
                        cute.arch.thread_idx()[0], 144, cute.arch.block_dim()[0]
                    ):
                        a, b = index // 12, index % 12
                        if a <= b:
                            partial.store(
                                src.as_read_view().load(
                                    12
                                    + 6 * sym_index(a // 3, b // 3, 4)
                                    + sym_index(a % 3, b % 3, 3)
                                ),
                                (w, chunk, 12 + sym_index(a, b, 12)),
                            )
                else:
                    for i in cutlass.range(
                        cute.arch.thread_idx()[0], channels, cute.arch.block_dim()[0]
                    ):
                        partial.store(src.as_read_view().load(i), (w, slot, i))
