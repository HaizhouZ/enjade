"""Predict mesh and rigid bodies while counting active analytic planes."""

from cutlass.cute import Boolean, Int32
from kCuteDSL.aot import AotSpec, SymbolicTensorSpec, SymDim, aot_kernel, variants
from kCuteDSL.core import CuteKernel, GMemRead, GMemReadWrite, GMemWrite, LaunchConfig
from kCuteDSL.dsl import cute, cutlass
from kCuteDSL.types import F32, I32, CuteStreamLike, CuteTensorLike

from enjade.backend.device.spec import Addressable
from enjade.core.fields.spec import BodyPhaseId, Field
from enjade.solver.vertex.body_update.components import BodyUpdate
from enjade.solver.vertex.body_update.spec import BodyUpdateSpec
from enjade.solver.vertex.predict.common import predict_axis
from enjade.solver.vertex.predict.components import PlaneCounts
from enjade.solver.vertex.predict.spec import PredictSpec


@aot_kernel("solver_vertex_predict_planes")
@variants(PredictSpec(256, 0), PredictSpec(256, 1), PredictSpec(256, 12))
class PredictPlanesKernel(CuteKernel[PredictSpec]):
    @classmethod
    def default_spec(cls) -> PredictSpec:
        return PredictSpec(256, 0)

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="solver_vertex_predict_planes",
            tensors=(
                SymbolicTensorSpec(
                    "arg_body_assembly_diagnostic",
                    "int32",
                    (
                        SymDim("arg_body_assembly_diagnostic0"),
                        SymDim("arg_body_assembly_diagnostic1"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                    optional=True,
                    enabled=self.spec.with_bodies != 0,
                ),
                SymbolicTensorSpec(
                    "arg_body_assembly_displacement",
                    "float32",
                    (
                        SymDim("arg_body_assembly_displacement0"),
                        SymDim("arg_body_assembly_displacement1"),
                        SymDim("arg_body_assembly_displacement2"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                    optional=True,
                    enabled=self.spec.with_bodies != 0,
                ),
                SymbolicTensorSpec(
                    "arg_body_data_anchor",
                    "float32",
                    (
                        SymDim("arg_body_data_anchor0"),
                        SymDim("arg_body_data_anchor1"),
                        SymDim("arg_body_data_anchor2"),
                    ),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                    optional=True,
                    enabled=self.spec.with_bodies != 0,
                ),
                SymbolicTensorSpec(
                    "arg_body_data_basis",
                    "float32",
                    (
                        SymDim("arg_body_data_basis0"),
                        SymDim("arg_body_data_basis1"),
                        SymDim("arg_body_data_basis2"),
                        SymDim("arg_body_data_basis3"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                    optional=True,
                    enabled=self.spec.with_bodies == 12,
                ),
                SymbolicTensorSpec(
                    "arg_body_data_committed",
                    "float32",
                    (
                        SymDim("arg_body_data_committed0"),
                        SymDim("arg_body_data_committed1"),
                        SymDim("arg_body_data_committed2"),
                    ),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                    optional=True,
                    enabled=self.spec.with_bodies != 0,
                ),
                SymbolicTensorSpec(
                    "arg_body_data_factor",
                    "float32",
                    (
                        SymDim("arg_body_data_factor0"),
                        SymDim("arg_body_data_factor1"),
                    ),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                    optional=True,
                    enabled=self.spec.with_bodies != 0,
                ),
                SymbolicTensorSpec(
                    "arg_body_data_force",
                    "float32",
                    (
                        SymDim("arg_body_data_force0"),
                        SymDim("arg_body_data_force1"),
                        SymDim("arg_body_data_force2"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                    optional=True,
                    enabled=self.spec.with_bodies != 0,
                ),
                SymbolicTensorSpec(
                    "arg_body_data_inertia",
                    "float32",
                    (
                        SymDim("arg_body_data_inertia0"),
                        SymDim("arg_body_data_inertia1"),
                        SymDim("arg_body_data_inertia2"),
                    ),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                    optional=True,
                    enabled=self.spec.with_bodies != 0,
                ),
                SymbolicTensorSpec(
                    "arg_body_data_mode",
                    "int32",
                    (SymDim("arg_body_data_mode0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                    optional=True,
                    enabled=self.spec.with_bodies != 0,
                ),
                SymbolicTensorSpec(
                    "arg_body_data_motion",
                    "float32",
                    (
                        SymDim("arg_body_data_motion0"),
                        SymDim("arg_body_data_motion1"),
                        SymDim("arg_body_data_motion2"),
                    ),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                    optional=True,
                    enabled=self.spec.with_bodies != 0,
                ),
                SymbolicTensorSpec(
                    "arg_body_data_parameters",
                    "float32",
                    (
                        SymDim("arg_body_data_parameters0"),
                        SymDim("arg_body_data_parameters1"),
                        SymDim("arg_body_data_parameters2"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                    optional=True,
                    enabled=self.spec.with_bodies == 12,
                ),
                SymbolicTensorSpec(
                    "arg_body_data_params",
                    "float32",
                    (
                        SymDim("arg_body_data_params0"),
                        SymDim("arg_body_data_params1"),
                        SymDim("arg_body_data_params2"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                    optional=True,
                    enabled=self.spec.with_bodies == 1,
                ),
                SymbolicTensorSpec(
                    "arg_body_data_prior",
                    "float32",
                    (
                        SymDim("arg_body_data_prior0"),
                        SymDim("arg_body_data_prior1"),
                        SymDim("arg_body_data_prior2"),
                    ),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                    optional=True,
                    enabled=self.spec.with_bodies != 0,
                ),
                SymbolicTensorSpec(
                    "arg_body_data_rdot",
                    "float32",
                    (
                        SymDim("arg_body_data_rdot0"),
                        SymDim("arg_body_data_rdot1"),
                        SymDim("arg_body_data_rdot2"),
                        SymDim("arg_body_data_rdot3"),
                    ),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                    optional=True,
                    enabled=self.spec.with_bodies == 1,
                ),
                SymbolicTensorSpec(
                    "arg_body_data_target",
                    "float32",
                    (
                        SymDim("arg_body_data_target0"),
                        SymDim("arg_body_data_target1"),
                        SymDim("arg_body_data_target2"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                    optional=True,
                    enabled=self.spec.with_bodies != 0,
                ),
                SymbolicTensorSpec(
                    "arg_body_data_trial",
                    "float32",
                    (
                        SymDim("arg_body_data_trial0"),
                        SymDim("arg_body_data_trial1"),
                        SymDim("arg_body_data_trial2"),
                    ),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                    optional=True,
                    enabled=self.spec.with_bodies != 0,
                ),
                SymbolicTensorSpec(
                    "arg_body_data_velocity",
                    "float32",
                    (
                        SymDim("arg_body_data_velocity0"),
                        SymDim("arg_body_data_velocity1"),
                        SymDim("arg_body_data_velocity2"),
                    ),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                    optional=True,
                    enabled=self.spec.with_bodies != 0,
                ),
                SymbolicTensorSpec(
                    "arg_integration_displacement",
                    "float32",
                    (
                        SymDim("arg_integration_displacement0"),
                        SymDim("arg_integration_displacement1"),
                        SymDim("arg_integration_displacement2"),
                    ),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_integration_factors",
                    "float32",
                    (
                        SymDim("arg_integration_factors0"),
                        SymDim("arg_integration_factors1"),
                    ),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_integration_force",
                    "float32",
                    (
                        SymDim("arg_integration_force0"),
                        SymDim("arg_integration_force1"),
                        SymDim("arg_integration_force2"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_integration_gravity",
                    "float32",
                    (
                        SymDim("arg_integration_gravity0"),
                        SymDim("arg_integration_gravity1"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_integration_integers",
                    "int32",
                    (
                        SymDim("arg_integration_integers0"),
                        SymDim("arg_integration_integers1"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_integration_positions",
                    "float32",
                    (
                        SymDim("arg_integration_positions0"),
                        SymDim("arg_integration_positions1"),
                        SymDim("arg_integration_positions2"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_integration_scalars",
                    "float32",
                    (
                        SymDim("arg_integration_scalars0"),
                        SymDim("arg_integration_scalars1"),
                    ),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_integration_status",
                    "int32",
                    (
                        SymDim("arg_integration_status0"),
                        SymDim("arg_integration_status1"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_integration_target",
                    "float32",
                    (
                        SymDim("arg_integration_target0"),
                        SymDim("arg_integration_target1"),
                        SymDim("arg_integration_target2"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_integration_velocity",
                    "float32",
                    (
                        SymDim("arg_integration_velocity0"),
                        SymDim("arg_integration_velocity1"),
                        SymDim("arg_integration_velocity2"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_plane_counts",
                    "int32",
                    (SymDim("arg_plane_counts0"),),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_plane_table",
                    "float32",
                    (
                        SymDim("arg_plane_table0"),
                        SymDim("arg_plane_table1"),
                        SymDim("arg_plane_table2"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
            ),
            enable_tvm_ffi=False,
        )

    def launch_config(self, worlds: int, vertices: int, bodies: int) -> LaunchConfig:
        assert worlds > 0 and vertices + bodies > 0
        return LaunchConfig(
            grid=((vertices + 255) // 256 + (bodies + 127) // 128, worlds, 1),
            block=(256, 1, 1),
        )

    @cute.jit
    def launch(
        self,
        arg_body_assembly_diagnostic: CuteTensorLike | None,
        arg_body_assembly_displacement: CuteTensorLike | None,
        arg_body_data_anchor: CuteTensorLike | None,
        arg_body_data_basis: CuteTensorLike | None,
        arg_body_data_committed: CuteTensorLike | None,
        arg_body_data_factor: CuteTensorLike | None,
        arg_body_data_force: CuteTensorLike | None,
        arg_body_data_inertia: CuteTensorLike | None,
        arg_body_data_mode: CuteTensorLike | None,
        arg_body_data_motion: CuteTensorLike | None,
        arg_body_data_parameters: CuteTensorLike | None,
        arg_body_data_params: CuteTensorLike | None,
        arg_body_data_prior: CuteTensorLike | None,
        arg_body_data_rdot: CuteTensorLike | None,
        arg_body_data_target: CuteTensorLike | None,
        arg_body_data_trial: CuteTensorLike | None,
        arg_body_data_velocity: CuteTensorLike | None,
        arg_integration_displacement: CuteTensorLike,
        arg_integration_factors: CuteTensorLike,
        arg_integration_force: CuteTensorLike,
        arg_integration_gravity: CuteTensorLike,
        arg_integration_integers: CuteTensorLike,
        arg_integration_positions: CuteTensorLike,
        arg_integration_scalars: CuteTensorLike,
        arg_integration_status: CuteTensorLike,
        arg_integration_target: CuteTensorLike,
        arg_integration_velocity: CuteTensorLike,
        arg_plane_counts: Addressable,
        arg_plane_table: CuteTensorLike,
        swept: Boolean,
        mpm_end: Int32,
        stream: CuteStreamLike,
    ) -> None:
        worlds = cute.size(arg_integration_positions, mode=[0])
        vertices = cute.size(arg_integration_positions, mode=[1])
        planes = cute.size(arg_plane_table, mode=[1])
        bodies, body_count = cutlass.Int32(0), cutlass.Int32(0)
        if cutlass.const_expr(self.spec.with_bodies != 0):
            assert arg_body_data_trial is not None and arg_body_data_mode is not None
            bodies = cute.size(arg_body_data_trial, mode=[1])
            body_count = cute.size(arg_body_data_mode, mode=[0])
        arg_body_assembly_diagnostic_view: GMemRead[I32] | None = None
        if cutlass.const_expr(self.spec.with_bodies != 0):
            assert arg_body_assembly_diagnostic is not None
            arg_body_assembly_diagnostic_view = GMemRead(
                arg_body_assembly_diagnostic, alignment_bytes=4
            )
        arg_body_assembly_displacement_view: GMemRead[F32] | None = None
        if cutlass.const_expr(self.spec.with_bodies != 0):
            assert arg_body_assembly_displacement is not None
            arg_body_assembly_displacement_view = GMemRead(
                arg_body_assembly_displacement, alignment_bytes=4
            )
        arg_body_data_anchor_view: GMemReadWrite[F32] | None = None
        if cutlass.const_expr(self.spec.with_bodies != 0):
            assert arg_body_data_anchor is not None
            arg_body_data_anchor_view = GMemReadWrite(
                arg_body_data_anchor, alignment_bytes=4
            )
        arg_body_data_basis_view: GMemRead[F32] | None = None
        if cutlass.const_expr(self.spec.with_bodies == 12):
            assert arg_body_data_basis is not None
            arg_body_data_basis_view = GMemRead(arg_body_data_basis, alignment_bytes=4)
        arg_body_data_committed_view: GMemReadWrite[F32] | None = None
        if cutlass.const_expr(self.spec.with_bodies != 0):
            assert arg_body_data_committed is not None
            arg_body_data_committed_view = GMemReadWrite(
                arg_body_data_committed, alignment_bytes=4
            )
        arg_body_data_factor_view: GMemReadWrite[F32] | None = None
        if cutlass.const_expr(self.spec.with_bodies != 0):
            assert arg_body_data_factor is not None
            arg_body_data_factor_view = GMemReadWrite(
                arg_body_data_factor, alignment_bytes=4
            )
        arg_body_data_force_view: GMemRead[F32] | None = None
        if cutlass.const_expr(self.spec.with_bodies != 0):
            assert arg_body_data_force is not None
            arg_body_data_force_view = GMemRead(arg_body_data_force, alignment_bytes=4)
        arg_body_data_inertia_view: GMemWrite[F32] | None = None
        if cutlass.const_expr(self.spec.with_bodies != 0):
            assert arg_body_data_inertia is not None
            arg_body_data_inertia_view = GMemWrite(
                arg_body_data_inertia, alignment_bytes=4
            )
        arg_body_data_mode_view: GMemRead[I32] | None = None
        if cutlass.const_expr(self.spec.with_bodies != 0):
            assert arg_body_data_mode is not None
            arg_body_data_mode_view = GMemRead(arg_body_data_mode, alignment_bytes=4)
        arg_body_data_motion_view: GMemReadWrite[F32] | None = None
        if cutlass.const_expr(self.spec.with_bodies != 0):
            assert arg_body_data_motion is not None
            arg_body_data_motion_view = GMemReadWrite(
                arg_body_data_motion, alignment_bytes=4
            )
        arg_body_data_parameters_view: GMemRead[F32] | None = None
        if cutlass.const_expr(self.spec.with_bodies == 12):
            assert arg_body_data_parameters is not None
            arg_body_data_parameters_view = GMemRead(
                arg_body_data_parameters, alignment_bytes=4
            )
        arg_body_data_params_view: GMemRead[F32] | None = None
        if cutlass.const_expr(self.spec.with_bodies == 1):
            assert arg_body_data_params is not None
            arg_body_data_params_view = GMemRead(
                arg_body_data_params, alignment_bytes=4
            )
        arg_body_data_prior_view: GMemReadWrite[F32] | None = None
        if cutlass.const_expr(self.spec.with_bodies != 0):
            assert arg_body_data_prior is not None
            arg_body_data_prior_view = GMemReadWrite(
                arg_body_data_prior, alignment_bytes=4
            )
        arg_body_data_rdot_view: GMemReadWrite[F32] | None = None
        if cutlass.const_expr(self.spec.with_bodies == 1):
            assert arg_body_data_rdot is not None
            arg_body_data_rdot_view = GMemReadWrite(
                arg_body_data_rdot, alignment_bytes=4
            )
        arg_body_data_target_view: GMemRead[F32] | None = None
        if cutlass.const_expr(self.spec.with_bodies != 0):
            assert arg_body_data_target is not None
            arg_body_data_target_view = GMemRead(
                arg_body_data_target, alignment_bytes=4
            )
        arg_body_data_trial_view: GMemReadWrite[F32] | None = None
        if cutlass.const_expr(self.spec.with_bodies != 0):
            assert arg_body_data_trial is not None
            arg_body_data_trial_view = GMemReadWrite(
                arg_body_data_trial, alignment_bytes=4
            )
        arg_body_data_velocity_view: GMemReadWrite[F32] | None = None
        if cutlass.const_expr(self.spec.with_bodies != 0):
            assert arg_body_data_velocity is not None
            arg_body_data_velocity_view = GMemReadWrite(
                arg_body_data_velocity, alignment_bytes=4
            )
        arg_integration_displacement_view: GMemWrite[F32] = GMemWrite(
            arg_integration_displacement, alignment_bytes=4
        )
        arg_integration_factors_view: GMemWrite[F32] = GMemWrite(
            arg_integration_factors, alignment_bytes=4
        )
        arg_integration_force_view: GMemRead[F32] = GMemRead(
            arg_integration_force, alignment_bytes=4
        )
        arg_integration_gravity_view: GMemRead[F32] = GMemRead(
            arg_integration_gravity, alignment_bytes=4
        )
        arg_integration_integers_view: GMemRead[I32] = GMemRead(
            arg_integration_integers, alignment_bytes=4
        )
        arg_integration_positions_view: GMemRead[F32] = GMemRead(
            arg_integration_positions, alignment_bytes=4
        )
        arg_integration_scalars_view: GMemReadWrite[F32] = GMemReadWrite(
            arg_integration_scalars, alignment_bytes=4
        )
        arg_integration_status_view: GMemRead[I32] = GMemRead(
            arg_integration_status, alignment_bytes=4
        )
        arg_integration_target_view: GMemRead[F32] = GMemRead(
            arg_integration_target, alignment_bytes=4
        )
        arg_integration_velocity_view: GMemRead[F32] = GMemRead(
            arg_integration_velocity, alignment_bytes=4
        )
        arg_plane_counts_view: GMemReadWrite[I32] = GMemReadWrite(
            arg_plane_counts, alignment_bytes=4
        )
        arg_plane_table_view: GMemRead[F32] = GMemRead(
            arg_plane_table, alignment_bytes=4
        )
        body = BodyUpdate(
            BodyUpdateSpec(self.spec.with_bodies, BodyPhaseId.BEGIN),
            arg_body_assembly_diagnostic_view,
            arg_body_assembly_displacement_view,
            arg_body_data_anchor_view,
            arg_body_data_basis_view,
            arg_body_data_committed_view,
            arg_body_data_factor_view,
            arg_body_data_force_view,
            arg_body_data_inertia_view,
            arg_body_data_mode_view,
            arg_body_data_motion_view,
            arg_body_data_parameters_view,
            arg_body_data_params_view,
            arg_body_data_prior_view,
            arg_body_data_rdot_view,
            arg_body_data_target_view,
            arg_body_data_trial_view,
            arg_body_data_velocity_view,
            arg_integration_integers_view,
            arg_integration_scalars,
            arg_integration_status,
            arg_integration_gravity_view,
        )
        counts = PlaneCounts(
            self.spec,
            arg_plane_counts.iterator,
            cutlass.Int64(arg_plane_counts.stride[0]),
        )
        jobs = cute.ceil_div(bodies, 128)
        self.kernel(
            arg_integration_displacement_view,
            arg_integration_factors_view,
            arg_integration_force_view,
            arg_integration_gravity_view,
            arg_integration_integers_view,
            arg_integration_positions_view,
            arg_integration_scalars_view,
            arg_integration_status_view,
            arg_integration_target_view,
            arg_integration_velocity_view,
            arg_plane_counts_view,
            arg_plane_table_view,
            body,
            counts,
            vertices,
            body_count,
            planes,
            jobs,
            swept,
            mpm_end,
        ).launch(
            grid=(jobs + cute.ceil_div(vertices, 256), worlds, 1),
            block=(256, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        arg_integration_displacement: GMemWrite[F32],
        arg_integration_factors: GMemWrite[F32],
        arg_integration_force: GMemRead[F32],
        arg_integration_gravity: GMemRead[F32],
        arg_integration_integers: GMemRead[I32],
        arg_integration_positions: GMemRead[F32],
        arg_integration_scalars: GMemReadWrite[F32],
        arg_integration_status: GMemRead[I32],
        arg_integration_target: GMemRead[F32],
        arg_integration_velocity: GMemRead[F32],
        arg_plane_counts: GMemReadWrite[I32],
        arg_plane_table: GMemRead[F32],
        body: BodyUpdate,
        counts: PlaneCounts,
        vertices: Int32,
        body_count: Int32,
        planes: Int32,
        jobs: Int32,
        swept: Boolean,
        mpm_end: Int32,
    ) -> None:
        task, world, _ = cute.arch.block_idx()
        if cutlass.const_expr(self.spec.with_bodies != 0) and task < jobs:
            for lane in cutlass.range(
                cute.arch.thread_idx()[0], 128, cute.arch.block_dim()[0]
            ):
                index = task * 128 + lane
                if index < body_count:
                    body.update(world, index)
        if task >= jobs:
            vertex = (task - jobs) * 256 + cute.arch.thread_idx()[0]
            if vertex < vertices:
                arg_integration_factors.store(1.0, (world, vertex))
                for axis in cutlass.range_constexpr(3):
                    predict_axis(
                        world,
                        vertex,
                        cutlass.Int32(axis),
                        mpm_end,
                        arg_integration_displacement,
                        arg_integration_force,
                        arg_integration_gravity,
                        arg_integration_integers,
                        arg_integration_positions,
                        arg_integration_scalars,
                        arg_integration_target,
                        arg_integration_velocity,
                    )
                point = cute.make_rmem_tensor(cute.make_layout((3,)), cutlass.Float32)
                for axis in cutlass.range_constexpr(3):
                    point[axis] = arg_integration_positions.load((world, vertex, axis))
                mask = arg_integration_integers.load((0, Field.collision_vertex_mask))
                if (
                    mask == 0
                    or arg_integration_integers.load((world, mask + vertex)) != 0
                ):
                    for plane in cutlass.range(planes):
                        dist = -cutlass.Float32(arg_plane_table.load((world, plane, 7)))
                        future = -cutlass.Float32(
                            arg_plane_table.load((world, plane, 7))
                        )
                        for k in cutlass.range_constexpr(3):
                            coord = point[k]
                            if arg_plane_table.load((world, plane, 15)) != 0:
                                coord = arg_integration_scalars.load(
                                    (
                                        world,
                                        arg_integration_integers.load((0, Field.old_q))
                                        + 3 * vertex
                                        + k,
                                    )
                                )
                            dist += arg_plane_table.load((world, plane, k)) * coord
                            future += arg_plane_table.load(
                                (world, plane, k)
                            ) * arg_integration_scalars.load(
                                (
                                    world,
                                    arg_integration_integers.load((0, Field.inertia))
                                    + 3 * vertex
                                    + k,
                                )
                            )
                        if arg_plane_table.load((world, plane, 15)) != 0:
                            future = dist
                        flags = arg_integration_integers.load(
                            (
                                world,
                                arg_integration_integers.load((0, Field.particle_flags))
                                + vertex,
                            )
                        )
                        live = flags & 1 != 0 and min(
                            dist, future if swept else dist
                        ) < arg_plane_table.load((world, plane, 14))
                        if live:
                            counts.add(world)
