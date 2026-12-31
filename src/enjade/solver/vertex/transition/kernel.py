"""Parallel independent rigid-body and point updates."""

from cutlass.cute import Int32
from kCuteDSL.aot import AotSpec, SymbolicTensorSpec, SymDim, aot_kernel, variants
from kCuteDSL.core import CuteKernel, GMemRead, GMemReadWrite, GMemWrite, LaunchConfig
from kCuteDSL.dsl import cute, cutlass
from kCuteDSL.types import F32, I32, CuteStreamLike, CuteTensorLike

from enjade.backend.device.components import StatusFlags
from enjade.backend.device.spec import Addressable
from enjade.solver.vertex.state.common import update_state_point
from enjade.solver.vertex.state.spec import PointStateSpec
from enjade.solver.vertex.transition.common import publish_coordinate
from enjade.solver.vertex.transition.components import (
    BodyReads,
    SurfaceViews,
    TransitionState,
)
from enjade.solver.vertex.transition.spec import JointAnchorSpec, TransitionSpec


@aot_kernel("solver_dual_state_parallel_transition")
@variants(
    TransitionSpec(1, 6),
    TransitionSpec(1, 12),
    TransitionSpec(2, 6),
    TransitionSpec(2, 12),
    TransitionSpec(3, 6),
    TransitionSpec(3, 12),
    TransitionSpec(4, 6),
    TransitionSpec(4, 12),
)
class ParallelTransitionKernel(CuteKernel[TransitionSpec]):
    @classmethod
    def default_spec(cls) -> TransitionSpec:
        return TransitionSpec(1, 6)

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="solver_dual_state_parallel_transition",
            tensors=(
                SymbolicTensorSpec(
                    "body_transition_assembly_displacement",
                    "float32",
                    (
                        SymDim("body_transition_assembly_displacement0"),
                        SymDim("body_transition_assembly_displacement1"),
                        SymDim("body_transition_assembly_displacement2"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "body_transition_data_anchor",
                    "float32",
                    (
                        SymDim("body_transition_data_anchor0"),
                        SymDim("body_transition_data_anchor1"),
                        SymDim("body_transition_data_anchor2"),
                    ),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "body_transition_data_basis",
                    "float32",
                    (
                        SymDim("body_transition_data_basis0"),
                        SymDim("body_transition_data_basis1"),
                        SymDim("body_transition_data_basis2"),
                        SymDim("body_transition_data_basis3"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                    optional=True,
                    enabled=self.spec.body_dofs == 12,
                ),
                SymbolicTensorSpec(
                    "body_transition_data_committed",
                    "float32",
                    (
                        SymDim("body_transition_data_committed0"),
                        SymDim("body_transition_data_committed1"),
                        SymDim("body_transition_data_committed2"),
                    ),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "body_transition_data_factor",
                    "float32",
                    (
                        SymDim("body_transition_data_factor0"),
                        SymDim("body_transition_data_factor1"),
                    ),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "body_transition_data_force",
                    "float32",
                    (
                        SymDim("body_transition_data_force0"),
                        SymDim("body_transition_data_force1"),
                        SymDim("body_transition_data_force2"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "body_transition_data_inertia",
                    "float32",
                    (
                        SymDim("body_transition_data_inertia0"),
                        SymDim("body_transition_data_inertia1"),
                        SymDim("body_transition_data_inertia2"),
                    ),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "body_transition_data_mode",
                    "int32",
                    (SymDim("body_transition_data_mode0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "body_transition_data_motion",
                    "float32",
                    (
                        SymDim("body_transition_data_motion0"),
                        SymDim("body_transition_data_motion1"),
                        SymDim("body_transition_data_motion2"),
                    ),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "body_transition_data_parameters",
                    "float32",
                    (
                        SymDim("body_transition_data_parameters0"),
                        SymDim("body_transition_data_parameters1"),
                        SymDim("body_transition_data_parameters2"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                    optional=True,
                    enabled=self.spec.body_dofs == 12,
                ),
                SymbolicTensorSpec(
                    "body_transition_data_params",
                    "float32",
                    (
                        SymDim("body_transition_data_params0"),
                        SymDim("body_transition_data_params1"),
                        SymDim("body_transition_data_params2"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                    optional=True,
                    enabled=self.spec.body_dofs == 6,
                ),
                SymbolicTensorSpec(
                    "body_transition_data_prior",
                    "float32",
                    (
                        SymDim("body_transition_data_prior0"),
                        SymDim("body_transition_data_prior1"),
                        SymDim("body_transition_data_prior2"),
                    ),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "body_transition_data_rdot",
                    "float32",
                    (
                        SymDim("body_transition_data_rdot0"),
                        SymDim("body_transition_data_rdot1"),
                        SymDim("body_transition_data_rdot2"),
                        SymDim("body_transition_data_rdot3"),
                    ),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                    optional=True,
                    enabled=self.spec.body_dofs == 6,
                ),
                SymbolicTensorSpec(
                    "body_transition_data_target",
                    "float32",
                    (
                        SymDim("body_transition_data_target0"),
                        SymDim("body_transition_data_target1"),
                        SymDim("body_transition_data_target2"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "body_transition_data_trial",
                    "float32",
                    (
                        SymDim("body_transition_data_trial0"),
                        SymDim("body_transition_data_trial1"),
                        SymDim("body_transition_data_trial2"),
                    ),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "body_transition_data_velocity",
                    "float32",
                    (
                        SymDim("body_transition_data_velocity0"),
                        SymDim("body_transition_data_velocity1"),
                        SymDim("body_transition_data_velocity2"),
                    ),
                    4,
                    "readwrite",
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
                SymbolicTensorSpec(
                    "integration_aligned",
                    "float32",
                    (
                        SymDim("integration_aligned0"),
                        SymDim("integration_aligned1"),
                        SymDim("integration_aligned2"),
                    ),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "integration_anchor",
                    "float32",
                    (
                        SymDim("integration_anchor0"),
                        SymDim("integration_anchor1"),
                        SymDim("integration_anchor2"),
                    ),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "integration_displacement",
                    "float32",
                    (
                        SymDim("integration_displacement0"),
                        SymDim("integration_displacement1"),
                        SymDim("integration_displacement2"),
                    ),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "integration_factors",
                    "float32",
                    (
                        SymDim("integration_factors0"),
                        SymDim("integration_factors1"),
                    ),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "integration_gravity",
                    "float32",
                    (
                        SymDim("integration_gravity0"),
                        SymDim("integration_gravity1"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "integration_integers",
                    "int32",
                    (
                        SymDim("integration_integers0"),
                        SymDim("integration_integers1"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "integration_positions",
                    "float32",
                    (
                        SymDim("integration_positions0"),
                        SymDim("integration_positions1"),
                        SymDim("integration_positions2"),
                    ),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "integration_scalars",
                    "float32",
                    (
                        SymDim("integration_scalars0"),
                        SymDim("integration_scalars1"),
                    ),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "integration_status",
                    "int32",
                    (
                        SymDim("integration_status0"),
                        SymDim("integration_status1"),
                    ),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "integration_target",
                    "float32",
                    (
                        SymDim("integration_target0"),
                        SymDim("integration_target1"),
                        SymDim("integration_target2"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "integration_trial",
                    "float32",
                    (
                        SymDim("integration_trial0"),
                        SymDim("integration_trial1"),
                        SymDim("integration_trial2"),
                    ),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "integration_velocity",
                    "float32",
                    (
                        SymDim("integration_velocity0"),
                        SymDim("integration_velocity1"),
                        SymDim("integration_velocity2"),
                    ),
                    4,
                    "write",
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
            ),
            enable_tvm_ffi=False,
        )

    def launch_config(self, worlds: int, vertices: int, bodies: int) -> LaunchConfig:
        assert worlds > 0 and vertices + bodies > 0
        return LaunchConfig(
            grid=((vertices + 127) // 128 + (bodies + 127) // 128, worlds, 1),
            block=(128, 1, 1),
        )

    @cute.jit
    def launch(
        self,
        body_transition_assembly_displacement: CuteTensorLike,
        body_transition_data_anchor: CuteTensorLike,
        body_transition_data_basis: CuteTensorLike | None,
        body_transition_data_committed: CuteTensorLike,
        body_transition_data_factor: CuteTensorLike,
        body_transition_data_force: CuteTensorLike,
        body_transition_data_inertia: CuteTensorLike,
        body_transition_data_mode: CuteTensorLike,
        body_transition_data_motion: CuteTensorLike,
        body_transition_data_parameters: CuteTensorLike | None,
        body_transition_data_params: CuteTensorLike | None,
        body_transition_data_prior: CuteTensorLike,
        body_transition_data_rdot: CuteTensorLike | None,
        body_transition_data_target: CuteTensorLike,
        body_transition_data_trial: CuteTensorLike,
        body_transition_data_velocity: CuteTensorLike,
        diagnostic: CuteTensorLike,
        integration_aligned: CuteTensorLike,
        integration_anchor: CuteTensorLike,
        integration_displacement: CuteTensorLike,
        integration_factors: CuteTensorLike,
        integration_gravity: CuteTensorLike,
        integration_integers: CuteTensorLike,
        integration_positions: CuteTensorLike,
        integration_scalars: CuteTensorLike,
        integration_status: Addressable,
        integration_target: CuteTensorLike,
        integration_trial: CuteTensorLike,
        integration_velocity: CuteTensorLike,
        plane_table: CuteTensorLike,
        stream: CuteStreamLike,
    ) -> None:
        worlds = cute.size(integration_positions, mode=[0])
        vertices = cute.size(integration_positions, mode=[1])
        bodies = cute.size(body_transition_data_trial, mode=[1])
        body_count = cute.size(body_transition_data_mode, mode=[0])
        planes = cute.size(plane_table, mode=[1])
        body_transition_assembly_displacement_view: GMemRead[F32] = GMemRead(
            body_transition_assembly_displacement, alignment_bytes=4
        )
        body_transition_data_anchor_view: GMemReadWrite[F32] = GMemReadWrite(
            body_transition_data_anchor, alignment_bytes=4
        )
        body_transition_data_basis_view: GMemRead[F32] | None = None
        if cutlass.const_expr(self.spec.body_dofs == 12):
            assert body_transition_data_basis is not None
            body_transition_data_basis_view = GMemRead(
                body_transition_data_basis, alignment_bytes=4
            )
        body_transition_data_committed_view: GMemReadWrite[F32] = GMemReadWrite(
            body_transition_data_committed, alignment_bytes=4
        )
        body_transition_data_factor_view: GMemReadWrite[F32] = GMemReadWrite(
            body_transition_data_factor, alignment_bytes=4
        )
        body_transition_data_force_view: GMemRead[F32] = GMemRead(
            body_transition_data_force, alignment_bytes=4
        )
        body_transition_data_inertia_view: GMemWrite[F32] = GMemWrite(
            body_transition_data_inertia, alignment_bytes=4
        )
        body_transition_data_mode_view: GMemRead[I32] = GMemRead(
            body_transition_data_mode, alignment_bytes=4
        )
        body_transition_data_motion_view: GMemReadWrite[F32] = GMemReadWrite(
            body_transition_data_motion, alignment_bytes=4
        )
        body_transition_data_parameters_view: GMemRead[F32] | None = None
        if cutlass.const_expr(self.spec.body_dofs == 12):
            assert body_transition_data_parameters is not None
            body_transition_data_parameters_view = GMemRead(
                body_transition_data_parameters, alignment_bytes=4
            )
        body_transition_data_params_view: GMemRead[F32] | None = None
        if cutlass.const_expr(self.spec.body_dofs == 6):
            assert body_transition_data_params is not None
            body_transition_data_params_view = GMemRead(
                body_transition_data_params, alignment_bytes=4
            )
        body_transition_data_prior_view: GMemReadWrite[F32] = GMemReadWrite(
            body_transition_data_prior, alignment_bytes=4
        )
        body_transition_data_rdot_view: GMemReadWrite[F32] | None = None
        if cutlass.const_expr(self.spec.body_dofs == 6):
            assert body_transition_data_rdot is not None
            body_transition_data_rdot_view = GMemReadWrite(
                body_transition_data_rdot, alignment_bytes=4
            )
        body_transition_data_target_view: GMemRead[F32] = GMemRead(
            body_transition_data_target, alignment_bytes=4
        )
        body_transition_data_trial_view: GMemReadWrite[F32] = GMemReadWrite(
            body_transition_data_trial, alignment_bytes=4
        )
        body_transition_data_velocity_view: GMemReadWrite[F32] = GMemReadWrite(
            body_transition_data_velocity, alignment_bytes=4
        )
        diagnostic_view: GMemRead[I32] = GMemRead(diagnostic, alignment_bytes=4)
        integration_aligned_view: GMemWrite[F32] = GMemWrite(
            integration_aligned, alignment_bytes=4
        )
        integration_anchor_view: GMemReadWrite[F32] = GMemReadWrite(
            integration_anchor, alignment_bytes=4
        )
        integration_displacement_view: GMemReadWrite[F32] = GMemReadWrite(
            integration_displacement, alignment_bytes=4
        )
        integration_factors_view: GMemReadWrite[F32] = GMemReadWrite(
            integration_factors, alignment_bytes=4
        )
        integration_gravity_view: GMemRead[F32] = GMemRead(
            integration_gravity, alignment_bytes=4
        )
        integration_integers_view: GMemRead[I32] = GMemRead(
            integration_integers, alignment_bytes=4
        )
        integration_positions_view: GMemReadWrite[F32] = GMemReadWrite(
            integration_positions, alignment_bytes=4
        )
        integration_scalars_view: GMemReadWrite[F32] = GMemReadWrite(
            integration_scalars, alignment_bytes=4
        )
        integration_status_view: GMemReadWrite[I32] = GMemReadWrite(
            integration_status, alignment_bytes=4
        )
        integration_target_view: GMemRead[F32] = GMemRead(
            integration_target, alignment_bytes=4
        )
        integration_trial_view: GMemReadWrite[F32] = GMemReadWrite(
            integration_trial, alignment_bytes=4
        )
        integration_velocity_view: GMemWrite[F32] = GMemWrite(
            integration_velocity, alignment_bytes=4
        )
        plane_table_view: GMemRead[F32] = GMemRead(plane_table, alignment_bytes=4)
        body_reads = BodyReads(self.spec, integration_scalars, integration_status)
        flags = StatusFlags(
            PointStateSpec(self.spec.mode, 128),
            integration_status.iterator,
            cutlass.Int64(integration_status.stride[0]),
        )
        state = TransitionState(
            self.spec,
            body_transition_assembly_displacement_view,
            body_transition_data_anchor_view,
            body_transition_data_basis_view,
            body_transition_data_committed_view,
            body_transition_data_factor_view,
            body_transition_data_force_view,
            body_transition_data_inertia_view,
            body_transition_data_mode_view,
            body_transition_data_motion_view,
            body_transition_data_parameters_view,
            body_transition_data_params_view,
            body_transition_data_prior_view,
            body_transition_data_rdot_view,
            body_transition_data_target_view,
            body_transition_data_trial_view,
            body_transition_data_velocity_view,
            diagnostic_view,
            integration_aligned_view,
            integration_anchor_view,
            integration_displacement_view,
            integration_factors_view,
            integration_gravity_view,
            integration_integers_view,
            integration_positions_view,
            integration_scalars_view,
            integration_status_view,
            integration_target_view,
            integration_trial_view,
            integration_velocity_view,
            plane_table_view,
            body_reads,
            flags,
            planes,
        )
        jobs = cute.ceil_div(bodies, 128)
        self.kernel(state, vertices, body_count, jobs).launch(
            grid=(jobs + cute.ceil_div(vertices, 128), worlds, 1),
            block=(128, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self, state: TransitionState, vertices: Int32, bodies: Int32, jobs: Int32
    ) -> None:
        block, world, _ = cute.arch.block_idx()
        lane = cute.arch.thread_idx()[0]
        if block < jobs:
            body = block * 128 + lane
            if body < bodies:
                state.body(world, body)
        else:
            vertex = (block - jobs) * 128 + lane
            if vertex < vertices:
                state.point(world, vertex)


@aot_kernel("solver_dual_state_dual_transition")
@variants(
    TransitionSpec(1, 6),
    TransitionSpec(2, 6),
    TransitionSpec(3, 6),
    TransitionSpec(4, 6),
    TransitionSpec(1, 12),
    TransitionSpec(2, 12),
    TransitionSpec(3, 12),
)
class DualTransitionKernel(CuteKernel[TransitionSpec]):
    @classmethod
    def default_spec(cls) -> TransitionSpec:
        return TransitionSpec(1, 6)

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="solver_dual_state_dual_transition",
            tensors=(
                SymbolicTensorSpec(
                    "body_transition_assembly_displacement",
                    "float32",
                    (
                        SymDim("body_transition_assembly_displacement0"),
                        SymDim("body_transition_assembly_displacement1"),
                        SymDim("body_transition_assembly_displacement2"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "body_transition_data_anchor",
                    "float32",
                    (
                        SymDim("body_transition_data_anchor0"),
                        SymDim("body_transition_data_anchor1"),
                        SymDim("body_transition_data_anchor2"),
                    ),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "body_transition_data_basis",
                    "float32",
                    (
                        SymDim("body_transition_data_basis0"),
                        SymDim("body_transition_data_basis1"),
                        SymDim("body_transition_data_basis2"),
                        SymDim("body_transition_data_basis3"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                    optional=True,
                    enabled=self.spec.body_dofs == 12,
                ),
                SymbolicTensorSpec(
                    "body_transition_data_committed",
                    "float32",
                    (
                        SymDim("body_transition_data_committed0"),
                        SymDim("body_transition_data_committed1"),
                        SymDim("body_transition_data_committed2"),
                    ),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "body_transition_data_factor",
                    "float32",
                    (
                        SymDim("body_transition_data_factor0"),
                        SymDim("body_transition_data_factor1"),
                    ),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "body_transition_data_force",
                    "float32",
                    (
                        SymDim("body_transition_data_force0"),
                        SymDim("body_transition_data_force1"),
                        SymDim("body_transition_data_force2"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "body_transition_data_inertia",
                    "float32",
                    (
                        SymDim("body_transition_data_inertia0"),
                        SymDim("body_transition_data_inertia1"),
                        SymDim("body_transition_data_inertia2"),
                    ),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "body_transition_data_mode",
                    "int32",
                    (SymDim("body_transition_data_mode0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "body_transition_data_motion",
                    "float32",
                    (
                        SymDim("body_transition_data_motion0"),
                        SymDim("body_transition_data_motion1"),
                        SymDim("body_transition_data_motion2"),
                    ),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "body_transition_data_parameters",
                    "float32",
                    (
                        SymDim("body_transition_data_parameters0"),
                        SymDim("body_transition_data_parameters1"),
                        SymDim("body_transition_data_parameters2"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                    optional=True,
                    enabled=self.spec.body_dofs == 12,
                ),
                SymbolicTensorSpec(
                    "body_transition_data_params",
                    "float32",
                    (
                        SymDim("body_transition_data_params0"),
                        SymDim("body_transition_data_params1"),
                        SymDim("body_transition_data_params2"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                    optional=True,
                    enabled=self.spec.body_dofs == 6,
                ),
                SymbolicTensorSpec(
                    "body_transition_data_prior",
                    "float32",
                    (
                        SymDim("body_transition_data_prior0"),
                        SymDim("body_transition_data_prior1"),
                        SymDim("body_transition_data_prior2"),
                    ),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "body_transition_data_rdot",
                    "float32",
                    (
                        SymDim("body_transition_data_rdot0"),
                        SymDim("body_transition_data_rdot1"),
                        SymDim("body_transition_data_rdot2"),
                        SymDim("body_transition_data_rdot3"),
                    ),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                    optional=True,
                    enabled=self.spec.body_dofs == 6,
                ),
                SymbolicTensorSpec(
                    "body_transition_data_target",
                    "float32",
                    (
                        SymDim("body_transition_data_target0"),
                        SymDim("body_transition_data_target1"),
                        SymDim("body_transition_data_target2"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "body_transition_data_trial",
                    "float32",
                    (
                        SymDim("body_transition_data_trial0"),
                        SymDim("body_transition_data_trial1"),
                        SymDim("body_transition_data_trial2"),
                    ),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "body_transition_data_velocity",
                    "float32",
                    (
                        SymDim("body_transition_data_velocity0"),
                        SymDim("body_transition_data_velocity1"),
                        SymDim("body_transition_data_velocity2"),
                    ),
                    4,
                    "readwrite",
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
                SymbolicTensorSpec(
                    "integration_aligned",
                    "float32",
                    (
                        SymDim("integration_aligned0"),
                        SymDim("integration_aligned1"),
                        SymDim("integration_aligned2"),
                    ),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "integration_anchor",
                    "float32",
                    (
                        SymDim("integration_anchor0"),
                        SymDim("integration_anchor1"),
                        SymDim("integration_anchor2"),
                    ),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "integration_displacement",
                    "float32",
                    (
                        SymDim("integration_displacement0"),
                        SymDim("integration_displacement1"),
                        SymDim("integration_displacement2"),
                    ),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "integration_factors",
                    "float32",
                    (
                        SymDim("integration_factors0"),
                        SymDim("integration_factors1"),
                    ),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "integration_gravity",
                    "float32",
                    (
                        SymDim("integration_gravity0"),
                        SymDim("integration_gravity1"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "integration_integers",
                    "int32",
                    (
                        SymDim("integration_integers0"),
                        SymDim("integration_integers1"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "integration_positions",
                    "float32",
                    (
                        SymDim("integration_positions0"),
                        SymDim("integration_positions1"),
                        SymDim("integration_positions2"),
                    ),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "integration_scalars",
                    "float32",
                    (
                        SymDim("integration_scalars0"),
                        SymDim("integration_scalars1"),
                    ),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "integration_status",
                    "int32",
                    (
                        SymDim("integration_status0"),
                        SymDim("integration_status1"),
                    ),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "integration_target",
                    "float32",
                    (
                        SymDim("integration_target0"),
                        SymDim("integration_target1"),
                        SymDim("integration_target2"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "integration_trial",
                    "float32",
                    (
                        SymDim("integration_trial0"),
                        SymDim("integration_trial1"),
                        SymDim("integration_trial2"),
                    ),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "integration_velocity",
                    "float32",
                    (
                        SymDim("integration_velocity0"),
                        SymDim("integration_velocity1"),
                        SymDim("integration_velocity2"),
                    ),
                    4,
                    "write",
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
                    "body_transition_data_curve",
                    "float32",
                    (
                        SymDim("body_transition_data_curve0"),
                        SymDim("body_transition_data_curve1"),
                        SymDim("body_transition_data_curve2"),
                    ),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "body_transition_data_points",
                    "float32",
                    (
                        SymDim("body_transition_data_points0"),
                        SymDim("body_transition_data_points1"),
                        SymDim("body_transition_data_points2"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
            ),
            enable_tvm_ffi=False,
        )

    def launch_config(self, worlds: int, threads: int) -> LaunchConfig:
        assert worlds > 0 and threads > 0
        return LaunchConfig(grid=(worlds, 1, 1), block=(threads, 1, 1))

    @cute.jit
    def launch(
        self,
        body_transition_assembly_displacement: CuteTensorLike,
        body_transition_data_anchor: CuteTensorLike,
        body_transition_data_basis: CuteTensorLike | None,
        body_transition_data_committed: CuteTensorLike,
        body_transition_data_factor: CuteTensorLike,
        body_transition_data_force: CuteTensorLike,
        body_transition_data_inertia: CuteTensorLike,
        body_transition_data_mode: CuteTensorLike,
        body_transition_data_motion: CuteTensorLike,
        body_transition_data_parameters: CuteTensorLike | None,
        body_transition_data_params: CuteTensorLike | None,
        body_transition_data_prior: CuteTensorLike,
        body_transition_data_rdot: CuteTensorLike | None,
        body_transition_data_target: CuteTensorLike,
        body_transition_data_trial: CuteTensorLike,
        body_transition_data_velocity: CuteTensorLike,
        diagnostic: CuteTensorLike,
        integration_aligned: CuteTensorLike,
        integration_anchor: CuteTensorLike,
        integration_displacement: CuteTensorLike,
        integration_factors: CuteTensorLike,
        integration_gravity: CuteTensorLike,
        integration_integers: CuteTensorLike,
        integration_positions: CuteTensorLike,
        integration_scalars: CuteTensorLike,
        integration_status: Addressable,
        integration_target: CuteTensorLike,
        integration_trial: CuteTensorLike,
        integration_velocity: CuteTensorLike,
        plane_table: CuteTensorLike,
        body_transition_data_curve: CuteTensorLike,
        body_transition_data_points: CuteTensorLike,
        threads: Int32,
        stream: CuteStreamLike,
    ) -> None:
        worlds = cute.size(integration_positions, mode=[0])
        vertices = cute.size(integration_positions, mode=[1])
        bodies = cute.size(body_transition_data_trial, mode=[1])
        points = cute.size(body_transition_data_points, mode=[0])
        planes = cute.size(plane_table, mode=[1])
        body_transition_assembly_displacement_view: GMemRead[F32] = GMemRead(
            body_transition_assembly_displacement, alignment_bytes=4
        )
        body_transition_data_anchor_view: GMemReadWrite[F32] = GMemReadWrite(
            body_transition_data_anchor, alignment_bytes=4
        )
        body_transition_data_basis_view: GMemRead[F32] | None = None
        if cutlass.const_expr(self.spec.body_dofs == 12):
            assert body_transition_data_basis is not None
            body_transition_data_basis_view = GMemRead(
                body_transition_data_basis, alignment_bytes=4
            )
        body_transition_data_committed_view: GMemReadWrite[F32] = GMemReadWrite(
            body_transition_data_committed, alignment_bytes=4
        )
        body_transition_data_factor_view: GMemReadWrite[F32] = GMemReadWrite(
            body_transition_data_factor, alignment_bytes=4
        )
        body_transition_data_force_view: GMemRead[F32] = GMemRead(
            body_transition_data_force, alignment_bytes=4
        )
        body_transition_data_inertia_view: GMemWrite[F32] = GMemWrite(
            body_transition_data_inertia, alignment_bytes=4
        )
        body_transition_data_mode_view: GMemRead[I32] = GMemRead(
            body_transition_data_mode, alignment_bytes=4
        )
        body_transition_data_motion_view: GMemReadWrite[F32] = GMemReadWrite(
            body_transition_data_motion, alignment_bytes=4
        )
        body_transition_data_parameters_view: GMemRead[F32] | None = None
        if cutlass.const_expr(self.spec.body_dofs == 12):
            assert body_transition_data_parameters is not None
            body_transition_data_parameters_view = GMemRead(
                body_transition_data_parameters, alignment_bytes=4
            )
        body_transition_data_params_view: GMemRead[F32] | None = None
        if cutlass.const_expr(self.spec.body_dofs == 6):
            assert body_transition_data_params is not None
            body_transition_data_params_view = GMemRead(
                body_transition_data_params, alignment_bytes=4
            )
        body_transition_data_prior_view: GMemReadWrite[F32] = GMemReadWrite(
            body_transition_data_prior, alignment_bytes=4
        )
        body_transition_data_rdot_view: GMemReadWrite[F32] | None = None
        if cutlass.const_expr(self.spec.body_dofs == 6):
            assert body_transition_data_rdot is not None
            body_transition_data_rdot_view = GMemReadWrite(
                body_transition_data_rdot, alignment_bytes=4
            )
        body_transition_data_target_view: GMemRead[F32] = GMemRead(
            body_transition_data_target, alignment_bytes=4
        )
        body_transition_data_trial_view: GMemReadWrite[F32] = GMemReadWrite(
            body_transition_data_trial, alignment_bytes=4
        )
        body_transition_data_velocity_view: GMemReadWrite[F32] = GMemReadWrite(
            body_transition_data_velocity, alignment_bytes=4
        )
        diagnostic_view: GMemRead[I32] = GMemRead(diagnostic, alignment_bytes=4)
        integration_aligned_view: GMemWrite[F32] = GMemWrite(
            integration_aligned, alignment_bytes=4
        )
        integration_anchor_view: GMemReadWrite[F32] = GMemReadWrite(
            integration_anchor, alignment_bytes=4
        )
        integration_displacement_view: GMemReadWrite[F32] = GMemReadWrite(
            integration_displacement, alignment_bytes=4
        )
        integration_factors_view: GMemReadWrite[F32] = GMemReadWrite(
            integration_factors, alignment_bytes=4
        )
        integration_gravity_view: GMemRead[F32] = GMemRead(
            integration_gravity, alignment_bytes=4
        )
        integration_integers_view: GMemRead[I32] = GMemRead(
            integration_integers, alignment_bytes=4
        )
        integration_positions_view: GMemReadWrite[F32] = GMemReadWrite(
            integration_positions, alignment_bytes=4
        )
        integration_scalars_view: GMemReadWrite[F32] = GMemReadWrite(
            integration_scalars, alignment_bytes=4
        )
        integration_status_view: GMemReadWrite[I32] = GMemReadWrite(
            integration_status, alignment_bytes=4
        )
        integration_target_view: GMemRead[F32] = GMemRead(
            integration_target, alignment_bytes=4
        )
        integration_trial_view: GMemReadWrite[F32] = GMemReadWrite(
            integration_trial, alignment_bytes=4
        )
        integration_velocity_view: GMemWrite[F32] = GMemWrite(
            integration_velocity, alignment_bytes=4
        )
        plane_table_view: GMemRead[F32] = GMemRead(plane_table, alignment_bytes=4)
        body_transition_data_curve_view: GMemWrite[F32] = GMemWrite(
            body_transition_data_curve, alignment_bytes=4
        )
        body_transition_data_points_view: GMemRead[F32] = GMemRead(
            body_transition_data_points, alignment_bytes=4
        )
        body_reads = BodyReads(self.spec, integration_scalars, integration_status)
        flags = StatusFlags(
            PointStateSpec(self.spec.mode, 128),
            integration_status.iterator,
            cutlass.Int64(integration_status.stride[0]),
        )
        state = TransitionState(
            self.spec,
            body_transition_assembly_displacement_view,
            body_transition_data_anchor_view,
            body_transition_data_basis_view,
            body_transition_data_committed_view,
            body_transition_data_factor_view,
            body_transition_data_force_view,
            body_transition_data_inertia_view,
            body_transition_data_mode_view,
            body_transition_data_motion_view,
            body_transition_data_parameters_view,
            body_transition_data_params_view,
            body_transition_data_prior_view,
            body_transition_data_rdot_view,
            body_transition_data_target_view,
            body_transition_data_trial_view,
            body_transition_data_velocity_view,
            diagnostic_view,
            integration_aligned_view,
            integration_anchor_view,
            integration_displacement_view,
            integration_factors_view,
            integration_gravity_view,
            integration_integers_view,
            integration_positions_view,
            integration_scalars_view,
            integration_status_view,
            integration_target_view,
            integration_trial_view,
            integration_velocity_view,
            plane_table_view,
            body_reads,
            flags,
            planes,
        )
        surface = SurfaceViews(
            self.spec,
            body_transition_data_points_view,
            body_transition_data_curve_view,
            integration_integers_view,
            body_transition_data_anchor,
            body_transition_data_trial,
            body_transition_data_motion,
            integration_positions,
            integration_displacement,
            integration_aligned,
            integration_scalars,
            integration_anchor,
            integration_trial,
        )
        self.kernel(state, surface, vertices, bodies, points).launch(
            grid=(worlds, 1, 1), block=(threads, 1, 1), stream=stream
        )

    @cute.kernel
    def kernel(
        self,
        state: TransitionState,
        surface: SurfaceViews,
        vertices: Int32,
        bodies: Int32,
        points: Int32,
    ) -> None:
        world = cute.arch.block_idx()[0]
        lane = cute.arch.thread_idx()[0]
        body = lane - cute.ceil_div(vertices, 32) * 32
        if lane < vertices:
            state.point(world, lane)
        elif body >= 0 and body < bodies:
            state.body(world, body)
        if cutlass.const_expr(self.spec.mode != 4):
            cute.arch.sync_threads()
            if lane < points:
                surface.project(world, lane, vertices, points)


@aot_kernel("solver_dual_state_joint_anchor")
@variants(JointAnchorSpec(False), JointAnchorSpec(True))
class JointAnchorKernel(CuteKernel[JointAnchorSpec]):
    @classmethod
    def default_spec(cls) -> JointAnchorSpec:
        return JointAnchorSpec(False)

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="solver_dual_state_joint_anchor",
            tensors=(
                SymbolicTensorSpec(
                    "rows",
                    "int32",
                    (SymDim("rows0"),),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "body_transition_data_trial",
                    "float32",
                    (
                        SymDim("body_transition_data_trial0"),
                        SymDim("body_transition_data_trial1"),
                        SymDim("body_transition_data_trial2"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "body_transition_data_factor",
                    "float32",
                    (
                        SymDim("body_transition_data_factor0"),
                        SymDim("body_transition_data_factor1"),
                    ),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "fractions",
                    "float32",
                    (
                        SymDim("fractions0"),
                        SymDim("fractions1"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "columns",
                    "int32",
                    (SymDim("columns0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "body_transition_data_anchor",
                    "float32",
                    (
                        SymDim("body_transition_data_anchor0"),
                        SymDim("body_transition_data_anchor1"),
                        SymDim("body_transition_data_anchor2"),
                    ),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "body_transition_data_points",
                    "float32",
                    (
                        SymDim("body_transition_data_points0"),
                        SymDim("body_transition_data_points1"),
                        SymDim("body_transition_data_points2"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "body_transition_data_motion",
                    "float32",
                    (
                        SymDim("body_transition_data_motion0"),
                        SymDim("body_transition_data_motion1"),
                        SymDim("body_transition_data_motion2"),
                    ),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "body_transition_data_curve",
                    "float32",
                    (
                        SymDim("body_transition_data_curve0"),
                        SymDim("body_transition_data_curve1"),
                        SymDim("body_transition_data_curve2"),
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
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "integration_aligned",
                    "float32",
                    (
                        SymDim("integration_aligned0"),
                        SymDim("integration_aligned1"),
                        SymDim("integration_aligned2"),
                    ),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "integration_anchor",
                    "float32",
                    (
                        SymDim("integration_anchor0"),
                        SymDim("integration_anchor1"),
                        SymDim("integration_anchor2"),
                    ),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "integration_displacement",
                    "float32",
                    (
                        SymDim("integration_displacement0"),
                        SymDim("integration_displacement1"),
                        SymDim("integration_displacement2"),
                    ),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "integration_factors",
                    "float32",
                    (
                        SymDim("integration_factors0"),
                        SymDim("integration_factors1"),
                    ),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "integration_integers",
                    "int32",
                    (
                        SymDim("integration_integers0"),
                        SymDim("integration_integers1"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "integration_positions",
                    "float32",
                    (
                        SymDim("integration_positions0"),
                        SymDim("integration_positions1"),
                        SymDim("integration_positions2"),
                    ),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "integration_scalars",
                    "float32",
                    (
                        SymDim("integration_scalars0"),
                        SymDim("integration_scalars1"),
                    ),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "integration_status",
                    "int32",
                    (
                        SymDim("integration_status0"),
                        SymDim("integration_status1"),
                    ),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "integration_target",
                    "float32",
                    (
                        SymDim("integration_target0"),
                        SymDim("integration_target1"),
                        SymDim("integration_target2"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "integration_trial",
                    "float32",
                    (
                        SymDim("integration_trial0"),
                        SymDim("integration_trial1"),
                        SymDim("integration_trial2"),
                    ),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "integration_velocity",
                    "float32",
                    (
                        SymDim("integration_velocity0"),
                        SymDim("integration_velocity1"),
                        SymDim("integration_velocity2"),
                    ),
                    4,
                    "write",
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
            ),
            enable_tvm_ffi=False,
        )

    def launch_config(self, worlds: int) -> LaunchConfig:
        assert worlds > 0
        return LaunchConfig(grid=(worlds, 1, 1), block=(128, 1, 1))

    @cute.jit
    def launch(
        self,
        rows: CuteTensorLike,
        body_transition_data_trial: CuteTensorLike,
        body_transition_data_factor: CuteTensorLike,
        fractions: CuteTensorLike,
        columns: CuteTensorLike,
        body_transition_data_anchor: CuteTensorLike,
        body_transition_data_points: CuteTensorLike,
        body_transition_data_motion: CuteTensorLike,
        body_transition_data_curve: CuteTensorLike,
        diagnostic: CuteTensorLike,
        integration_aligned: CuteTensorLike,
        integration_anchor: CuteTensorLike,
        integration_displacement: CuteTensorLike,
        integration_factors: CuteTensorLike,
        integration_integers: CuteTensorLike,
        integration_positions: CuteTensorLike,
        integration_scalars: CuteTensorLike,
        integration_status: Addressable,
        integration_target: CuteTensorLike,
        integration_trial: CuteTensorLike,
        integration_velocity: CuteTensorLike,
        plane_table: CuteTensorLike,
        stream: CuteStreamLike,
    ) -> None:
        worlds = cute.size(body_transition_data_motion, mode=[0])
        bodies = cute.size(body_transition_data_motion, mode=[1])
        vertices = cute.size(integration_positions, mode=[1])
        points = cute.size(body_transition_data_points, mode=[0])
        planes = cute.size(plane_table, mode=[1])
        rows_view: GMemWrite[I32] = GMemWrite(rows, alignment_bytes=4)
        body_transition_data_trial_view: GMemRead[F32] = GMemRead(
            body_transition_data_trial, alignment_bytes=4
        )
        body_transition_data_factor_view: GMemWrite[F32] = GMemWrite(
            body_transition_data_factor, alignment_bytes=4
        )
        fractions_view: GMemRead[F32] = GMemRead(fractions, alignment_bytes=4)
        columns_view: GMemRead[I32] = GMemRead(columns, alignment_bytes=4)
        body_transition_data_anchor_view: GMemReadWrite[F32] = GMemReadWrite(
            body_transition_data_anchor, alignment_bytes=4
        )
        body_transition_data_points_view: GMemRead[F32] = GMemRead(
            body_transition_data_points, alignment_bytes=4
        )
        body_transition_data_motion_view: GMemReadWrite[F32] = GMemReadWrite(
            body_transition_data_motion, alignment_bytes=4
        )
        body_transition_data_curve_view: GMemWrite[F32] = GMemWrite(
            body_transition_data_curve, alignment_bytes=4
        )
        diagnostic_view: GMemRead[I32] = GMemRead(diagnostic, alignment_bytes=4)
        integration_aligned_view: GMemWrite[F32] = GMemWrite(
            integration_aligned, alignment_bytes=4
        )
        integration_anchor_view: GMemReadWrite[F32] = GMemReadWrite(
            integration_anchor, alignment_bytes=4
        )
        integration_displacement_view: GMemReadWrite[F32] = GMemReadWrite(
            integration_displacement, alignment_bytes=4
        )
        integration_factors_view: GMemReadWrite[F32] = GMemReadWrite(
            integration_factors, alignment_bytes=4
        )
        integration_integers_view: GMemRead[I32] = GMemRead(
            integration_integers, alignment_bytes=4
        )
        integration_positions_view: GMemReadWrite[F32] = GMemReadWrite(
            integration_positions, alignment_bytes=4
        )
        integration_scalars_view: GMemReadWrite[F32] = GMemReadWrite(
            integration_scalars, alignment_bytes=4
        )
        integration_status_view: GMemReadWrite[I32] = GMemReadWrite(
            integration_status, alignment_bytes=4
        )
        integration_target_view: GMemRead[F32] = GMemRead(
            integration_target, alignment_bytes=4
        )
        integration_trial_view: GMemReadWrite[F32] = GMemReadWrite(
            integration_trial, alignment_bytes=4
        )
        integration_velocity_view: GMemWrite[F32] = GMemWrite(
            integration_velocity, alignment_bytes=4
        )
        plane_table_view: GMemRead[F32] = GMemRead(plane_table, alignment_bytes=4)
        flags = StatusFlags(
            PointStateSpec(2, 128),
            integration_status.iterator,
            cutlass.Int64(integration_status.stride[0]),
        )
        phase = 3 if cutlass.const_expr(self.spec.publish) else 2
        surface = SurfaceViews(
            TransitionSpec(phase, 12),
            body_transition_data_points_view,
            body_transition_data_curve_view,
            integration_integers_view,
            body_transition_data_anchor,
            body_transition_data_trial,
            body_transition_data_motion,
            integration_positions,
            integration_displacement,
            integration_aligned,
            integration_scalars,
            integration_anchor,
            integration_trial,
        )
        self.kernel(
            rows_view,
            body_transition_data_trial_view,
            body_transition_data_factor_view,
            fractions_view,
            columns_view,
            body_transition_data_anchor_view,
            body_transition_data_points_view,
            body_transition_data_motion_view,
            diagnostic_view,
            integration_aligned_view,
            integration_anchor_view,
            integration_displacement_view,
            integration_factors_view,
            integration_integers_view,
            integration_positions_view,
            integration_scalars_view,
            integration_status_view,
            integration_target_view,
            integration_trial_view,
            integration_velocity_view,
            plane_table_view,
            surface,
            flags,
            bodies,
            vertices,
            points,
            planes,
        ).launch(grid=(worlds, 1, 1), block=(128, 1, 1), stream=stream)

    @cute.kernel
    def kernel(
        self,
        rows: GMemWrite[I32],
        body_transition_data_trial: GMemRead[F32],
        body_transition_data_factor: GMemWrite[F32],
        fractions: GMemRead[F32],
        columns: GMemRead[I32],
        body_transition_data_anchor: GMemReadWrite[F32],
        body_transition_data_points: GMemRead[F32],
        body_transition_data_motion: GMemReadWrite[F32],
        diagnostic: GMemRead[I32],
        integration_aligned: GMemWrite[F32],
        integration_anchor: GMemReadWrite[F32],
        integration_displacement: GMemReadWrite[F32],
        integration_factors: GMemReadWrite[F32],
        integration_integers: GMemRead[I32],
        integration_positions: GMemReadWrite[F32],
        integration_scalars: GMemReadWrite[F32],
        integration_status: GMemReadWrite[I32],
        integration_target: GMemRead[F32],
        integration_trial: GMemReadWrite[F32],
        integration_velocity: GMemWrite[F32],
        plane_table: GMemRead[F32],
        surface: SurfaceViews,
        flags: StatusFlags[PointStateSpec],
        bodies: Int32,
        vertices: Int32,
        points: Int32,
        planes: Int32,
    ) -> None:
        world = cute.arch.block_idx()[0]
        lane = cute.arch.thread_idx()[0]
        for at in cutlass.range(lane, 12 * bodies, 128):
            body, k = at // 12, at % 12
            if cutlass.const_expr(self.spec.publish):
                publish_coordinate(
                    fractions,
                    body_transition_data_motion,
                    columns,
                    integration_status,
                    body_transition_data_anchor,
                    world,
                    body,
                    k,
                )
            else:
                value = body_transition_data_trial.load(
                    (world, body, k)
                ) - body_transition_data_anchor.load((world, body, k))
                body_transition_data_motion.store(value, (world, body, k))
                if k == 0:
                    body_transition_data_factor.store(1.0, (world, body))
                if at == 0:
                    rows.store(0, world)
        cute.arch.sync_threads()
        soft = vertices - points
        for vertex in cutlass.range(lane, vertices, 128):
            if vertex >= soft:
                surface.project(world, vertex - soft, vertices, points)
            update_state_point(
                2,
                vertex,
                world,
                diagnostic,
                integration_aligned,
                integration_anchor,
                integration_displacement,
                integration_factors,
                integration_integers,
                integration_positions,
                integration_scalars,
                integration_status,
                integration_target,
                integration_trial,
                integration_velocity,
                plane_table,
                planes,
                flags,
            )


@aot_kernel("model_joint_block_publish")
class PublishKernel(CuteKernel[JointAnchorSpec]):
    @classmethod
    def default_spec(cls) -> JointAnchorSpec:
        return JointAnchorSpec(True)

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="publish",
            tensors=(
                SymbolicTensorSpec(
                    "JointPrevious",
                    "float32",
                    (
                        SymDim("JointPrevious_d0"),
                        SymDim("JointPrevious_d1"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "motion",
                    "float32",
                    (
                        SymDim("motion_d0"),
                        SymDim("motion_d1"),
                        SymDim("motion_d2"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "columns",
                    "int32",
                    (SymDim("columns_d0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "integration_status",
                    "int32",
                    (
                        SymDim("integration_status_d0"),
                        SymDim("integration_status_d1"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "rigid_anchor",
                    "float32",
                    (
                        SymDim("rigid_anchor_d0"),
                        SymDim("rigid_anchor_d1"),
                        SymDim("rigid_anchor_d2"),
                    ),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
            ),
            enable_tvm_ffi=False,
        )

    def launch_config(self, worlds: int, bodies: int) -> LaunchConfig:
        assert worlds > 0 and bodies > 0
        return LaunchConfig(
            grid=((bodies * 12 + 127) // 128, worlds, 1), block=(128, 1, 1)
        )

    @cute.jit
    def launch(
        self,
        JointPrevious: CuteTensorLike,
        motion: CuteTensorLike,
        columns: CuteTensorLike,
        integration_status: CuteTensorLike,
        rigid_anchor: CuteTensorLike,
        stream: CuteStreamLike,
    ) -> None:
        JointPrevious_view: GMemRead[F32] = GMemRead(JointPrevious, alignment_bytes=4)
        motion_view: GMemRead[F32] = GMemRead(motion, alignment_bytes=4)
        columns_view: GMemRead[I32] = GMemRead(columns, alignment_bytes=4)
        integration_status_view: GMemRead[I32] = GMemRead(
            integration_status, alignment_bytes=4
        )
        rigid_anchor_view: GMemReadWrite[F32] = GMemReadWrite(
            rigid_anchor, alignment_bytes=4
        )
        bodies = cute.size(motion, mode=[1])
        self.kernel(
            JointPrevious_view,
            motion_view,
            columns_view,
            integration_status_view,
            rigid_anchor_view,
            bodies,
        ).launch(
            grid=(cute.ceil_div(bodies * 12, 128), cute.size(motion, mode=[0]), 1),
            block=(128, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        JointPrevious: GMemRead[F32],
        motion: GMemRead[F32],
        columns: GMemRead[I32],
        integration_status: GMemRead[I32],
        rigid_anchor: GMemReadWrite[F32],
        bodies: Int32,
    ) -> None:
        block, world, _ = cute.arch.block_idx()
        at = block * 128 + cute.arch.thread_idx()[0]
        body, axis = at // 12, at % 12
        if body < bodies:
            publish_coordinate(
                JointPrevious,
                motion,
                columns,
                integration_status,
                rigid_anchor,
                world,
                body,
                axis,
            )


@aot_kernel("model_joint_block_maximal_path")
class MaximalPathKernel(CuteKernel[JointAnchorSpec]):
    @classmethod
    def default_spec(cls) -> JointAnchorSpec:
        return JointAnchorSpec(False)

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="maximal_path",
            tensors=(
                SymbolicTensorSpec(
                    "motion",
                    "float32",
                    (
                        SymDim("motion_d0"),
                        SymDim("motion_d1"),
                        SymDim("motion_d2"),
                    ),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "Rows",
                    "int32",
                    (SymDim("Rows_d0"),),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "anchor",
                    "float32",
                    (
                        SymDim("anchor_d0"),
                        SymDim("anchor_d1"),
                        SymDim("anchor_d2"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "trial",
                    "float32",
                    (
                        SymDim("trial_d0"),
                        SymDim("trial_d1"),
                        SymDim("trial_d2"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
            ),
            enable_tvm_ffi=False,
        )

    def launch_config(self, worlds: int, bodies: int) -> LaunchConfig:
        assert worlds > 0 and bodies > 0
        return LaunchConfig(
            grid=((bodies * 12 + 127) // 128, worlds, 1), block=(128, 1, 1)
        )

    @cute.jit
    def launch(
        self,
        motion: CuteTensorLike,
        Rows: CuteTensorLike,
        anchor: CuteTensorLike,
        trial: CuteTensorLike,
        stream: CuteStreamLike,
    ) -> None:
        motion_view: GMemWrite[F32] = GMemWrite(motion, alignment_bytes=4)
        Rows_view: GMemWrite[I32] = GMemWrite(Rows, alignment_bytes=4)
        anchor_view: GMemRead[F32] = GMemRead(anchor, alignment_bytes=4)
        trial_view: GMemRead[F32] = GMemRead(trial, alignment_bytes=4)
        bodies = cute.size(motion, mode=[1])
        self.kernel(motion_view, Rows_view, anchor_view, trial_view, bodies).launch(
            grid=(cute.ceil_div(bodies * 12, 128), cute.size(motion, mode=[0]), 1),
            block=(128, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        motion: GMemWrite[F32],
        Rows: GMemWrite[I32],
        anchor: GMemRead[F32],
        trial: GMemRead[F32],
        bodies: Int32,
    ) -> None:
        block, world, _ = cute.arch.block_idx()
        at = block * 128 + cute.arch.thread_idx()[0]
        body, axis = at // 12, at % 12
        if at == 0:
            Rows.store(0, world)
        if body < bodies:
            motion.store(
                trial.load((world, body, axis)) - anchor.load((world, body, axis)),
                (world, body, axis),
            )
