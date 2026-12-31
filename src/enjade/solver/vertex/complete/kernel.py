"""Complete vertex state and count live analytic planes."""

from cutlass.cute import Int32
from kCuteDSL.aot import AotSpec, SymbolicTensorSpec, SymDim, aot_kernel, variants
from kCuteDSL.core import CuteKernel, GMemRead, GMemReadWrite, GMemWrite, LaunchConfig
from kCuteDSL.dsl import cute, cutlass
from kCuteDSL.types import F32, I32, CuteStreamLike, CuteTensorLike

from enjade.backend.device.components import StatusFlags
from enjade.backend.device.spec import Addressable
from enjade.core.fields.spec import BodyPhaseId, Field
from enjade.core.operators.contact_owner.spec import OwnerSpec
from enjade.solver.vertex.body_update.components import BodyUpdate
from enjade.solver.vertex.body_update.spec import BodyUpdateSpec
from enjade.solver.vertex.complete.components import (
    AnalyticPose,
    CompletionCounters,
    CompletionScalars,
)
from enjade.solver.vertex.complete.spec import CompleteSpec
from enjade.solver.vertex.complete.workspace import CountWorkspace
from enjade.solver.vertex.plane_completion.components import PlaneCompletion
from enjade.solver.vertex.plane_completion.spec import PlaneCompletionSpec


@aot_kernel("solver_vertex_vertex_complete")
@variants(
    CompleteSpec(False, 128, False, 0, False),
    CompleteSpec(False, 128, False, 1, False),
    CompleteSpec(False, 128, False, 12, False),
    CompleteSpec(False, 128, True, 1, False),
    CompleteSpec(False, 128, True, 12, False),
    CompleteSpec(False, 128, False, 12, True),
    CompleteSpec(True, 128, False, 0, False),
    CompleteSpec(True, 128, True, 0, False),
    CompleteSpec(True, 128, False, 0, True),
)
class VertexCompleteKernel(CuteKernel[CompleteSpec]):
    @classmethod
    def default_spec(cls) -> CompleteSpec:
        return CompleteSpec(False, 128, False, 0, False)

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="solver_vertex_vertex_complete",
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
                    enabled=(not self.spec.prediction and self.spec.with_bodies != 0),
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
                    enabled=(not self.spec.prediction and self.spec.with_bodies != 0),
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
                    enabled=(not self.spec.prediction and self.spec.with_bodies != 0),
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
                    enabled=(not self.spec.prediction and self.spec.with_bodies == 12),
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
                    enabled=(not self.spec.prediction and self.spec.with_bodies != 0),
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
                    enabled=(not self.spec.prediction and self.spec.with_bodies != 0),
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
                    enabled=(not self.spec.prediction and self.spec.with_bodies != 0),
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
                    enabled=(not self.spec.prediction and self.spec.with_bodies != 0),
                ),
                SymbolicTensorSpec(
                    "arg_body_data_mode",
                    "int32",
                    (SymDim("arg_body_data_mode0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                    optional=True,
                    enabled=(not self.spec.prediction and self.spec.with_bodies != 0),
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
                    enabled=(not self.spec.prediction and self.spec.with_bodies != 0),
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
                    enabled=(not self.spec.prediction and self.spec.with_bodies == 12),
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
                    enabled=(not self.spec.prediction and self.spec.with_bodies == 1),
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
                    enabled=(
                        self.spec.analytic
                        if self.spec.prediction
                        else self.spec.with_bodies != 0
                    ),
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
                    enabled=(not self.spec.prediction and self.spec.with_bodies == 1),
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
                    enabled=(not self.spec.prediction and self.spec.with_bodies != 0),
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
                    enabled=(
                        self.spec.analytic
                        if self.spec.prediction
                        else self.spec.with_bodies != 0
                    ),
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
                    enabled=(not self.spec.prediction and self.spec.with_bodies != 0),
                ),
                SymbolicTensorSpec(
                    "arg_cursor",
                    "int32",
                    (
                        SymDim("arg_cursor0"),
                        SymDim("arg_cursor1"),
                    ),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_degrees",
                    "int32",
                    (
                        SymDim("arg_degrees0"),
                        SymDim("arg_degrees1"),
                    ),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_integration_aligned",
                    "float32",
                    (
                        SymDim("arg_integration_aligned0"),
                        SymDim("arg_integration_aligned1"),
                        SymDim("arg_integration_aligned2"),
                    ),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_integration_anchor",
                    "float32",
                    (
                        SymDim("arg_integration_anchor0"),
                        SymDim("arg_integration_anchor1"),
                        SymDim("arg_integration_anchor2"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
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
                    "readwrite",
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
                    "readwrite",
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
                    "readwrite",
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
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_local_error",
                    "int32",
                    (SymDim("arg_local_error0"),),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_plane_active",
                    "int32",
                    (
                        SymDim("arg_plane_active0"),
                        SymDim("arg_plane_active1"),
                        SymDim("arg_plane_active2"),
                    ),
                    4,
                    "readwrite",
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
                    "arg_plane_previous_normals",
                    "float32",
                    (
                        SymDim("arg_plane_previous_normals0"),
                        SymDim("arg_plane_previous_normals1"),
                        SymDim("arg_plane_previous_normals2"),
                    ),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_plane_recovered",
                    "float32",
                    (
                        SymDim("arg_plane_recovered0"),
                        SymDim("arg_plane_recovered1"),
                        SymDim("arg_plane_recovered2"),
                        SymDim("arg_plane_recovered3"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_plane_state",
                    "float32",
                    (
                        SymDim("arg_plane_state0"),
                        SymDim("arg_plane_state1"),
                        SymDim("arg_plane_state2"),
                        SymDim("arg_plane_state3"),
                    ),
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
        jobs = (
            (bodies + 127) // 128
            if self.spec.with_bodies and not self.spec.prediction
            else 0
        )
        return LaunchConfig(
            grid=(jobs + (vertices + 127) // 128, worlds, 1), block=(128, 1, 1)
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
        arg_cursor: CuteTensorLike,
        arg_degrees: CuteTensorLike,
        arg_integration_aligned: CuteTensorLike,
        arg_integration_anchor: CuteTensorLike,
        arg_integration_displacement: CuteTensorLike,
        arg_integration_factors: CuteTensorLike,
        arg_integration_gravity: CuteTensorLike,
        arg_integration_integers: CuteTensorLike,
        arg_integration_positions: CuteTensorLike,
        arg_integration_scalars: CuteTensorLike,
        arg_integration_status: Addressable,
        arg_local_error: Addressable,
        arg_plane_active: CuteTensorLike,
        arg_plane_counts: Addressable,
        arg_plane_previous_normals: CuteTensorLike,
        arg_plane_recovered: CuteTensorLike,
        arg_plane_state: CuteTensorLike,
        arg_plane_table: CuteTensorLike,
        stream: CuteStreamLike,
    ) -> None:
        worlds = cute.size(arg_integration_positions, mode=[0])
        vertices = cute.size(arg_integration_positions, mode=[1])
        planes = cute.size(arg_plane_table, mode=[1])
        bodies, body_count = cutlass.Int32(0), cutlass.Int32(0)
        pose_extent, prior_extent = cutlass.Int32(0), cutlass.Int32(0)
        if cutlass.const_expr(self.spec.with_bodies != 0):
            assert arg_body_data_trial is not None and arg_body_data_mode is not None
            bodies = cute.size(arg_body_data_trial, mode=[1])
            body_count = cute.size(arg_body_data_mode, mode=[0])
        if cutlass.const_expr(self.spec.analytic):
            assert arg_body_data_trial is not None and arg_body_data_prior is not None
            pose_extent = cute.size(arg_body_data_trial, mode=[2])
            prior_extent = cute.size(arg_body_data_prior, mode=[2])
        arg_body_assembly_diagnostic_view: GMemRead[I32] | None = None
        if cutlass.const_expr(not self.spec.prediction and self.spec.with_bodies != 0):
            assert arg_body_assembly_diagnostic is not None
            arg_body_assembly_diagnostic_view = GMemRead(
                arg_body_assembly_diagnostic, alignment_bytes=4
            )
        arg_body_assembly_displacement_view: GMemRead[F32] | None = None
        if cutlass.const_expr(not self.spec.prediction and self.spec.with_bodies != 0):
            assert arg_body_assembly_displacement is not None
            arg_body_assembly_displacement_view = GMemRead(
                arg_body_assembly_displacement, alignment_bytes=4
            )
        arg_body_data_anchor_view: GMemReadWrite[F32] | None = None
        if cutlass.const_expr(not self.spec.prediction and self.spec.with_bodies != 0):
            assert arg_body_data_anchor is not None
            arg_body_data_anchor_view = GMemReadWrite(
                arg_body_data_anchor, alignment_bytes=4
            )
        arg_body_data_basis_view: GMemRead[F32] | None = None
        if cutlass.const_expr(not self.spec.prediction and self.spec.with_bodies == 12):
            assert arg_body_data_basis is not None
            arg_body_data_basis_view = GMemRead(arg_body_data_basis, alignment_bytes=4)
        arg_body_data_committed_view: GMemReadWrite[F32] | None = None
        if cutlass.const_expr(not self.spec.prediction and self.spec.with_bodies != 0):
            assert arg_body_data_committed is not None
            arg_body_data_committed_view = GMemReadWrite(
                arg_body_data_committed, alignment_bytes=4
            )
        arg_body_data_factor_view: GMemReadWrite[F32] | None = None
        if cutlass.const_expr(not self.spec.prediction and self.spec.with_bodies != 0):
            assert arg_body_data_factor is not None
            arg_body_data_factor_view = GMemReadWrite(
                arg_body_data_factor, alignment_bytes=4
            )
        arg_body_data_force_view: GMemRead[F32] | None = None
        if cutlass.const_expr(not self.spec.prediction and self.spec.with_bodies != 0):
            assert arg_body_data_force is not None
            arg_body_data_force_view = GMemRead(arg_body_data_force, alignment_bytes=4)
        arg_body_data_inertia_view: GMemWrite[F32] | None = None
        if cutlass.const_expr(not self.spec.prediction and self.spec.with_bodies != 0):
            assert arg_body_data_inertia is not None
            arg_body_data_inertia_view = GMemWrite(
                arg_body_data_inertia, alignment_bytes=4
            )
        arg_body_data_mode_view: GMemRead[I32] | None = None
        if cutlass.const_expr(not self.spec.prediction and self.spec.with_bodies != 0):
            assert arg_body_data_mode is not None
            arg_body_data_mode_view = GMemRead(arg_body_data_mode, alignment_bytes=4)
        arg_body_data_motion_view: GMemReadWrite[F32] | None = None
        if cutlass.const_expr(not self.spec.prediction and self.spec.with_bodies != 0):
            assert arg_body_data_motion is not None
            arg_body_data_motion_view = GMemReadWrite(
                arg_body_data_motion, alignment_bytes=4
            )
        arg_body_data_parameters_view: GMemRead[F32] | None = None
        if cutlass.const_expr(not self.spec.prediction and self.spec.with_bodies == 12):
            assert arg_body_data_parameters is not None
            arg_body_data_parameters_view = GMemRead(
                arg_body_data_parameters, alignment_bytes=4
            )
        arg_body_data_params_view: GMemRead[F32] | None = None
        if cutlass.const_expr(not self.spec.prediction and self.spec.with_bodies == 1):
            assert arg_body_data_params is not None
            arg_body_data_params_view = GMemRead(
                arg_body_data_params, alignment_bytes=4
            )
        arg_body_data_prior_view: GMemReadWrite[F32] | None = None
        if cutlass.const_expr(
            self.spec.analytic if self.spec.prediction else self.spec.with_bodies != 0
        ):
            assert arg_body_data_prior is not None
            arg_body_data_prior_view = GMemReadWrite(
                arg_body_data_prior, alignment_bytes=4
            )
        arg_body_data_rdot_view: GMemReadWrite[F32] | None = None
        if cutlass.const_expr(not self.spec.prediction and self.spec.with_bodies == 1):
            assert arg_body_data_rdot is not None
            arg_body_data_rdot_view = GMemReadWrite(
                arg_body_data_rdot, alignment_bytes=4
            )
        arg_body_data_target_view: GMemRead[F32] | None = None
        if cutlass.const_expr(not self.spec.prediction and self.spec.with_bodies != 0):
            assert arg_body_data_target is not None
            arg_body_data_target_view = GMemRead(
                arg_body_data_target, alignment_bytes=4
            )
        arg_body_data_trial_view: GMemReadWrite[F32] | None = None
        if cutlass.const_expr(
            self.spec.analytic if self.spec.prediction else self.spec.with_bodies != 0
        ):
            assert arg_body_data_trial is not None
            arg_body_data_trial_view = GMemReadWrite(
                arg_body_data_trial, alignment_bytes=4
            )
        arg_body_data_velocity_view: GMemReadWrite[F32] | None = None
        if cutlass.const_expr(not self.spec.prediction and self.spec.with_bodies != 0):
            assert arg_body_data_velocity is not None
            arg_body_data_velocity_view = GMemReadWrite(
                arg_body_data_velocity, alignment_bytes=4
            )
        arg_cursor_view: GMemWrite[I32] = GMemWrite(arg_cursor, alignment_bytes=4)
        arg_degrees_view: GMemWrite[I32] = GMemWrite(arg_degrees, alignment_bytes=4)
        arg_integration_aligned_view: GMemWrite[F32] = GMemWrite(
            arg_integration_aligned, alignment_bytes=4
        )
        arg_integration_anchor_view: GMemRead[F32] = GMemRead(
            arg_integration_anchor, alignment_bytes=4
        )
        arg_integration_displacement_view: GMemReadWrite[F32] = GMemReadWrite(
            arg_integration_displacement, alignment_bytes=4
        )
        arg_integration_factors_view: GMemReadWrite[F32] = GMemReadWrite(
            arg_integration_factors, alignment_bytes=4
        )
        arg_integration_gravity_view: GMemRead[F32] = GMemRead(
            arg_integration_gravity, alignment_bytes=4
        )
        arg_integration_integers_view: GMemRead[I32] = GMemRead(
            arg_integration_integers, alignment_bytes=4
        )
        arg_integration_positions_view: GMemReadWrite[F32] = GMemReadWrite(
            arg_integration_positions, alignment_bytes=4
        )
        arg_integration_scalars_view: GMemReadWrite[F32] = GMemReadWrite(
            arg_integration_scalars, alignment_bytes=4
        )
        arg_integration_status_view: GMemReadWrite[I32] = GMemReadWrite(
            arg_integration_status, alignment_bytes=4
        )
        arg_local_error_view: GMemReadWrite[I32] = GMemReadWrite(
            arg_local_error, alignment_bytes=4
        )
        arg_plane_active_view: GMemReadWrite[I32] = GMemReadWrite(
            arg_plane_active, alignment_bytes=4
        )
        arg_plane_counts_view: GMemReadWrite[I32] = GMemReadWrite(
            arg_plane_counts, alignment_bytes=4
        )
        arg_plane_previous_normals_view: GMemWrite[F32] = GMemWrite(
            arg_plane_previous_normals, alignment_bytes=4
        )
        arg_plane_recovered_view: GMemRead[F32] = GMemRead(
            arg_plane_recovered, alignment_bytes=4
        )
        arg_plane_state_view: GMemReadWrite[F32] = GMemReadWrite(
            arg_plane_state, alignment_bytes=4
        )
        arg_plane_table_view: GMemRead[F32] = GMemRead(
            arg_plane_table, alignment_bytes=4
        )
        body = BodyUpdate(
            BodyUpdateSpec(self.spec.with_bodies, BodyPhaseId.MOTION),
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
        pose = AnalyticPose(self.spec, arg_body_data_trial, arg_body_data_prior)
        scalar_read = CompletionScalars(self.spec, arg_integration_scalars)
        flags = StatusFlags(
            OwnerSpec(),
            arg_integration_status.iterator,
            cutlass.Int64(arg_integration_status.stride[0]),
        )
        completion = PlaneCompletion(
            PlaneCompletionSpec(self.spec.analytic, self.spec.cloth_fb),
            arg_integration_integers_view,
            scalar_read.view,
            arg_plane_active_view,
            arg_plane_previous_normals_view,
            arg_plane_recovered_view,
            arg_plane_state_view,
            arg_plane_table_view,
            pose.pose,
            pose.prior,
            planes,
            pose_extent,
            prior_extent,
            flags,
        )
        counters = CompletionCounters(
            self.spec,
            arg_local_error.iterator,
            arg_plane_counts.iterator,
            cutlass.Int64(arg_plane_counts.stride[0]),
        )
        jobs = cutlass.Int32(0)
        if cutlass.const_expr(self.spec.with_bodies != 0 and not self.spec.prediction):
            jobs = cute.ceil_div(bodies, 128)
        self.kernel(
            arg_cursor_view,
            arg_degrees_view,
            arg_integration_aligned_view,
            arg_integration_anchor_view,
            arg_integration_displacement_view,
            arg_integration_factors_view,
            arg_integration_integers_view,
            arg_integration_positions_view,
            arg_integration_scalars_view,
            arg_integration_status_view,
            arg_local_error_view,
            arg_plane_counts_view,
            body,
            completion,
            counters,
            flags,
            vertices,
            body_count,
            jobs,
        ).launch(
            grid=(jobs + cute.ceil_div(vertices, 128), worlds, 1),
            block=(128, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        arg_cursor: GMemWrite[I32],
        arg_degrees: GMemWrite[I32],
        arg_integration_aligned: GMemWrite[F32],
        arg_integration_anchor: GMemRead[F32],
        arg_integration_displacement: GMemReadWrite[F32],
        arg_integration_factors: GMemReadWrite[F32],
        arg_integration_integers: GMemRead[I32],
        arg_integration_positions: GMemReadWrite[F32],
        arg_integration_scalars: GMemReadWrite[F32],
        arg_integration_status: GMemReadWrite[I32],
        arg_local_error: GMemReadWrite[I32],
        arg_plane_counts: GMemReadWrite[I32],
        body: BodyUpdate,
        completion: PlaneCompletion,
        counters: CompletionCounters,
        flags: StatusFlags[OwnerSpec],
        vertices: Int32,
        body_count: Int32,
        jobs: Int32,
    ) -> None:
        task, world, _ = cute.arch.block_idx()
        thread = cute.arch.thread_idx()[0]
        if (
            cutlass.const_expr(self.spec.with_bodies != 0 and not self.spec.prediction)
            and task < jobs
        ):
            index = task * 128 + thread
            if index < body_count:
                body.update(world, index)
        if task >= jobs:
            vertex = (task - jobs) * 128 + thread
            live_count = cutlass.Int32(0)
            if vertex < vertices:
                if vertex == 0 and arg_local_error.load(0) != 0:
                    flags.set(world, cutlass.Int32(2))
                position = cute.make_rmem_tensor(
                    cute.make_layout((3,)), cutlass.Float32
                )
                encoded = cute.make_rmem_tensor(cute.make_layout((4,)), cutlass.Float32)
                if (
                    cutlass.const_expr(self.spec.prediction)
                    and arg_integration_status.load((world, 2)) == 0
                ):
                    scale = arg_integration_factors.load((world, vertex))
                    for k in cutlass.range_constexpr(3):
                        position[k] = cute.math.fma(
                            arg_integration_displacement.load((world, vertex, k)),
                            scale,
                            arg_integration_scalars.load(
                                (
                                    world,
                                    arg_integration_integers.load((0, Field.reference))
                                    + vertex * 3
                                    + k,
                                )
                            ),
                        )
                    for k in cutlass.range_constexpr(3):
                        arg_integration_positions.store(position[k], (world, vertex, k))
                        encoded[k] = position[k]
                        if cutlass.Float32(encoded[k]).bitcast(
                            cutlass.Uint32
                        ) & cutlass.Uint32(2139095040) == cutlass.Uint32(2139095040):
                            counters.fail()
                            flags.set(world, cutlass.Int32(2))
                    encoded[3] = cutlass.Float32(0)
                    for k in cutlass.range_constexpr(4):
                        arg_integration_aligned.store(encoded[k], (vertex, world, k))
                else:
                    for k in cutlass.range_constexpr(3):
                        position[k] = arg_integration_positions.load((world, vertex, k))
                arg_integration_factors.store(1.0, (world, vertex))
                live = cute.make_rmem_tensor(cute.make_layout((1,)), cutlass.Int32)
                completion.complete(
                    self.spec.prediction, position, cutlass.Int32(vertex), world, live
                )
                live_count = live[0]
                for k in cutlass.range_constexpr(3):
                    reference = (
                        arg_integration_integers.load((0, Field.reference))
                        + vertex * 3
                        + k
                    )
                    if cutlass.const_expr(not self.spec.prediction):
                        accepted = arg_integration_anchor.load((world, vertex, k))
                        arg_integration_positions.store(accepted, (world, vertex, k))
                        arg_integration_scalars.store(accepted, (world, reference))
                        arg_integration_displacement.store(
                            position[k] - accepted, (world, vertex, k)
                        )
                        if cutlass.Float32(accepted).bitcast(
                            cutlass.Uint32
                        ) & cutlass.Uint32(2139095040) == cutlass.Uint32(2139095040):
                            flags.set(world, cutlass.Int32(2))
                    else:
                        arg_integration_scalars.store(position[k], (world, reference))
                        arg_integration_displacement.store(0.0, (world, vertex, k))
                arg_degrees.store(0, (world, vertex))
                arg_cursor.store(0, (world, vertex))
                if vertex == 0:
                    arg_degrees.store(0, (world, vertices))
            for level in cutlass.range_constexpr(5):
                live_count += cute.arch.shuffle_sync_down(live_count, 16 >> level)
            scratch = cutlass.utils.SmemAllocator().allocate_tensor(
                cutlass.Int32, cute.make_layout((4,)), 4
            )
            with CountWorkspace(self.spec, scratch) as workspace:
                with workspace.produce_stage() as dst:
                    if thread % 32 == 0:
                        dst.store(live_count, thread // 32)
                cute.arch.sync_threads()
                with workspace.consume_stage() as src:
                    if thread == 0:
                        total = cutlass.Int32(0)
                        for warp in cutlass.range_constexpr(4):
                            total += src.as_read_view().load(warp)
                        if total != 0:
                            counters.add(world, total)
