"""Graph-capturable reset and point-state refresh."""

from cutlass.cute import Int32, Int64
from kCuteDSL.aot import AotSpec, SymbolicTensorSpec, SymDim, aot_kernel, variants
from kCuteDSL.core import CuteKernel, GMemRead, GMemReadWrite, GMemWrite, LaunchConfig
from kCuteDSL.dsl import cute, cutlass
from kCuteDSL.types import F32, I32, CuteStreamLike, CuteTensorLike

from enjade.backend.aot.backend.common import set_conditional
from enjade.backend.device.components import StatusFlags
from enjade.backend.device.spec import Addressable
from enjade.solver.vertex.refresh.components import CachedRoute, ResetInputs
from enjade.solver.vertex.refresh.spec import RefreshSpec
from enjade.solver.vertex.state.common import update_state_point
from enjade.solver.vertex.state.spec import PointStateSpec


@aot_kernel("solver_dual_state_analytic_refresh")
@variants(RefreshSpec(False), RefreshSpec(True))
class AnalyticRefreshKernel(CuteKernel[RefreshSpec]):
    @classmethod
    def default_spec(cls) -> RefreshSpec:
        return RefreshSpec(False)

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="solver_dual_state_analytic_refresh",
            tensors=(
                SymbolicTensorSpec(
                    "diagnostic",
                    "int32",
                    (
                        SymDim("diagnostic0"),
                        SymDim("diagnostic1"),
                    ),
                    4,
                    "readwrite",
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
                    "readwrite",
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
                    "active",
                    "int32",
                    (SymDim("active0"),),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_assembly_data_contact_ends",
                    "int32",
                    (
                        SymDim("arg_assembly_data_contact_ends0"),
                        SymDim("arg_assembly_data_contact_ends1"),
                    ),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_history_control",
                    "int32",
                    (
                        SymDim("arg_history_control0"),
                        SymDim("arg_history_control1"),
                    ),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_plane_data_counts",
                    "int32",
                    (SymDim("arg_plane_data_counts0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_search_data_control",
                    "int32",
                    (
                        SymDim("arg_search_data_control0"),
                        SymDim("arg_search_data_control1"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                    optional=True,
                    enabled=self.spec.cached,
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
        active: CuteTensorLike,
        arg_assembly_data_contact_ends: CuteTensorLike,
        arg_history_control: CuteTensorLike,
        arg_plane_data_counts: CuteTensorLike,
        arg_search_data_control: CuteTensorLike | None,
        local_n: Int32,
        local_capacity: Int32,
        handle: Int64,
        stream: CuteStreamLike,
    ) -> None:
        worlds = cute.size(integration_integers, mode=[0])
        planes = cute.size(plane_table, mode=[1])
        diagnostic_view: GMemReadWrite[I32] = GMemReadWrite(
            diagnostic, alignment_bytes=4
        )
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
        integration_integers_view: GMemReadWrite[I32] = GMemReadWrite(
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
        active_view: GMemWrite[I32] = GMemWrite(active, alignment_bytes=4)
        arg_assembly_data_contact_ends_view: GMemWrite[I32] = GMemWrite(
            arg_assembly_data_contact_ends, alignment_bytes=4
        )
        arg_history_control_view: GMemReadWrite[I32] = GMemReadWrite(
            arg_history_control, alignment_bytes=4
        )
        arg_plane_data_counts_view: GMemRead[I32] = GMemRead(
            arg_plane_data_counts, alignment_bytes=4
        )
        arg_search_data_control_view: GMemRead[I32] | None = None
        if cutlass.const_expr(self.spec.cached):
            assert arg_search_data_control is not None
            arg_search_data_control_view = GMemRead(
                arg_search_data_control, alignment_bytes=4
            )
        reset = ResetInputs(
            self.spec,
            arg_assembly_data_contact_ends_view,
            arg_history_control_view,
            arg_plane_data_counts_view,
            integration_integers_view,
            integration_integers,
            integration_status,
            diagnostic,
            integration_status.iterator,
            cutlass.Int64(integration_status.stride[0]),
        )
        route = CachedRoute(self.spec, arg_search_data_control_view)
        flags = StatusFlags(
            PointStateSpec(5, 128),
            integration_status.iterator,
            cutlass.Int64(integration_status.stride[0]),
        )
        self.kernel(
            diagnostic_view,
            integration_aligned_view,
            integration_anchor_view,
            integration_displacement_view,
            integration_factors_view,
            integration_positions_view,
            integration_scalars_view,
            integration_status_view,
            integration_target_view,
            integration_trial_view,
            integration_velocity_view,
            plane_table_view,
            active_view,
            reset,
            route,
            flags,
            planes,
            local_n,
            local_capacity,
            handle,
        ).launch(grid=(worlds, 1, 1), block=(128, 1, 1), stream=stream)

    @cute.kernel
    def kernel(
        self,
        diagnostic: GMemReadWrite[I32],
        integration_aligned: GMemWrite[F32],
        integration_anchor: GMemReadWrite[F32],
        integration_displacement: GMemReadWrite[F32],
        integration_factors: GMemReadWrite[F32],
        integration_positions: GMemReadWrite[F32],
        integration_scalars: GMemReadWrite[F32],
        integration_status: GMemReadWrite[I32],
        integration_target: GMemRead[F32],
        integration_trial: GMemReadWrite[F32],
        integration_velocity: GMemWrite[F32],
        plane_table: GMemRead[F32],
        active: GMemWrite[I32],
        reset: ResetInputs,
        route: CachedRoute,
        flags: StatusFlags[PointStateSpec],
        planes: Int32,
        local_n: Int32,
        local_capacity: Int32,
        handle: Int64,
    ) -> None:
        world = cute.arch.block_idx()[0]
        lane = cute.arch.thread_idx()[0]
        full = cutlass.Boolean(False)
        if cutlass.const_expr(self.spec.cached):
            full = (
                integration_status.load((world, 0)) != 0
                or reset.history.load((world, 0)) == 0
                or reset.history.load((world, 1)) != 0
            )
            cute.arch.sync_threads()
        if not full:
            for vertex in cutlass.range(lane, local_n + 1, 128):
                reset.clear(world, vertex, local_n, local_capacity)
                if vertex < local_n:
                    update_state_point(
                        5,
                        vertex,
                        world,
                        reset.diagnostic,
                        integration_aligned,
                        integration_anchor,
                        integration_displacement,
                        integration_factors,
                        reset.integer_read,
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
            cute.arch.sync_threads()
            if lane < 3:
                diagnostic.store(
                    cutlass.Int32(
                        lane == 0 and integration_status.load((world, 2)) != 0
                    ),
                    (world, lane),
                )
            if lane == 0:
                active.store(0, 0)
        if cutlass.const_expr(self.spec.cached) and lane == 0:
            set_conditional(
                cutlass.Uint64(handle), cutlass.Uint32(route.route(world, full))
            )
