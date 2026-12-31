"""Complete accepted plane and contact history for one world per block."""

from cutlass.cute import Int32
from kCuteDSL.aot import AotSpec, SymbolicTensorSpec, SymDim, aot_kernel, variants
from kCuteDSL.core import CuteKernel, GMemRead, GMemReadWrite, GMemWrite, LaunchConfig
from kCuteDSL.dsl import cute, cutlass
from kCuteDSL.types import F32, I32, CuteStreamLike, CuteTensorLike

from enjade.backend.device.components import StatusFlags
from enjade.backend.device.spec import Addressable
from enjade.core.fields.spec import Field
from enjade.core.operators.contact_owner.spec import OwnerSpec
from enjade.core.operators.witness.common import finish_point
from enjade.solver.vertex.outer_finish.components import PlaneScalars
from enjade.solver.vertex.outer_finish.spec import OuterFinishSpec
from enjade.solver.vertex.outer_finish.workspace import PlaneCountWorkspace
from enjade.solver.vertex.plane_completion.components import PlaneCompletion
from enjade.solver.vertex.plane_completion.spec import PlaneCompletionSpec


@aot_kernel("solver_dual_state_outer_finish")
@variants(OuterFinishSpec(False), OuterFinishSpec(True))
class OuterFinishKernel(CuteKernel[OuterFinishSpec]):
    @classmethod
    def default_spec(cls) -> OuterFinishSpec:
        return OuterFinishSpec(False)

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="solver_dual_state_outer_finish",
            tensors=(
                SymbolicTensorSpec(
                    "arg_complete_cursor",
                    "int32",
                    (
                        SymDim("arg_complete_cursor0"),
                        SymDim("arg_complete_cursor1"),
                    ),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_complete_degrees",
                    "int32",
                    (
                        SymDim("arg_complete_degrees0"),
                        SymDim("arg_complete_degrees1"),
                    ),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_complete_local_error",
                    "int32",
                    (SymDim("arg_complete_local_error0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_complete_plane_active",
                    "int32",
                    (
                        SymDim("arg_complete_plane_active0"),
                        SymDim("arg_complete_plane_active1"),
                        SymDim("arg_complete_plane_active2"),
                    ),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_complete_plane_counts",
                    "int32",
                    (SymDim("arg_complete_plane_counts0"),),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_complete_plane_previous_normals",
                    "float32",
                    (
                        SymDim("arg_complete_plane_previous_normals0"),
                        SymDim("arg_complete_plane_previous_normals1"),
                        SymDim("arg_complete_plane_previous_normals2"),
                    ),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_complete_plane_recovered",
                    "float32",
                    (
                        SymDim("arg_complete_plane_recovered0"),
                        SymDim("arg_complete_plane_recovered1"),
                        SymDim("arg_complete_plane_recovered2"),
                        SymDim("arg_complete_plane_recovered3"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_complete_plane_state",
                    "float32",
                    (
                        SymDim("arg_complete_plane_state0"),
                        SymDim("arg_complete_plane_state1"),
                        SymDim("arg_complete_plane_state2"),
                        SymDim("arg_complete_plane_state3"),
                    ),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_complete_plane_table",
                    "float32",
                    (
                        SymDim("arg_complete_plane_table0"),
                        SymDim("arg_complete_plane_table1"),
                        SymDim("arg_complete_plane_table2"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_contact_history_control",
                    "int32",
                    (
                        SymDim("arg_contact_history_control0"),
                        SymDim("arg_contact_history_control1"),
                    ),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_contact_history_previous",
                    "int32",
                    (
                        SymDim("arg_contact_history_previous0"),
                        SymDim("arg_contact_history_previous1"),
                    ),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_contact_history_rows",
                    "int32",
                    (
                        SymDim("arg_contact_history_rows0"),
                        SymDim("arg_contact_history_rows1"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_contact_history_state",
                    "float32",
                    (
                        SymDim("arg_contact_history_state0"),
                        SymDim("arg_contact_history_state1"),
                        SymDim("arg_contact_history_state2"),
                    ),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_contact_inputs",
                    "float32",
                    (
                        SymDim("arg_contact_inputs0"),
                        SymDim("arg_contact_inputs1"),
                        SymDim("arg_contact_inputs2"),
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
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_body_pose",
                    "float32",
                    (
                        SymDim("arg_body_pose0"),
                        SymDim("arg_body_pose1"),
                        SymDim("arg_body_pose2"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                    optional=True,
                    enabled=self.spec.analytic,
                ),
                SymbolicTensorSpec(
                    "arg_body_prior",
                    "float32",
                    (
                        SymDim("arg_body_prior0"),
                        SymDim("arg_body_prior1"),
                        SymDim("arg_body_prior2"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                    optional=True,
                    enabled=self.spec.analytic,
                ),
            ),
            enable_tvm_ffi=False,
        )

    def launch_config(self, worlds: int, threads: int) -> LaunchConfig:
        assert worlds > 0 and threads > 0 and threads % 32 == 0
        return LaunchConfig(
            grid=(worlds, 1, 1), block=(threads, 1, 1), smem_bytes=4 * (threads // 32)
        )

    @cute.jit
    def launch(
        self,
        arg_complete_cursor: CuteTensorLike,
        arg_complete_degrees: CuteTensorLike,
        arg_complete_local_error: CuteTensorLike,
        arg_complete_plane_active: CuteTensorLike,
        arg_complete_plane_counts: CuteTensorLike,
        arg_complete_plane_previous_normals: CuteTensorLike,
        arg_complete_plane_recovered: CuteTensorLike,
        arg_complete_plane_state: CuteTensorLike,
        arg_complete_plane_table: CuteTensorLike,
        arg_contact_history_control: CuteTensorLike,
        arg_contact_history_previous: CuteTensorLike,
        arg_contact_history_rows: CuteTensorLike,
        arg_contact_history_state: CuteTensorLike,
        arg_contact_inputs: CuteTensorLike,
        arg_integration_displacement: CuteTensorLike,
        arg_integration_factors: CuteTensorLike,
        arg_integration_integers: CuteTensorLike,
        arg_integration_positions: CuteTensorLike,
        arg_integration_scalars: CuteTensorLike,
        arg_integration_status: Addressable,
        arg_body_pose: CuteTensorLike | None,
        arg_body_prior: CuteTensorLike | None,
        threads: Int32,
        stream: CuteStreamLike,
    ) -> None:
        worlds = cute.size(arg_integration_positions, mode=[0])
        vertices = cute.size(arg_integration_positions, mode=[1])
        capacity = cute.size(arg_contact_history_rows, mode=[1])
        planes = cute.size(arg_complete_plane_table, mode=[1])
        pose_extent, prior_extent = cutlass.Int32(0), cutlass.Int32(0)
        arg_complete_cursor_view: GMemWrite[I32] = GMemWrite(
            arg_complete_cursor, alignment_bytes=4
        )
        arg_complete_degrees_view: GMemWrite[I32] = GMemWrite(
            arg_complete_degrees, alignment_bytes=4
        )
        arg_complete_local_error_view: GMemRead[I32] = GMemRead(
            arg_complete_local_error, alignment_bytes=4
        )
        arg_complete_plane_active_view: GMemReadWrite[I32] = GMemReadWrite(
            arg_complete_plane_active, alignment_bytes=4
        )
        arg_complete_plane_counts_view: GMemWrite[I32] = GMemWrite(
            arg_complete_plane_counts, alignment_bytes=4
        )
        arg_complete_plane_previous_normals_view: GMemWrite[F32] = GMemWrite(
            arg_complete_plane_previous_normals, alignment_bytes=4
        )
        arg_complete_plane_recovered_view: GMemRead[F32] = GMemRead(
            arg_complete_plane_recovered, alignment_bytes=4
        )
        arg_complete_plane_state_view: GMemReadWrite[F32] = GMemReadWrite(
            arg_complete_plane_state, alignment_bytes=4
        )
        arg_complete_plane_table_view: GMemRead[F32] = GMemRead(
            arg_complete_plane_table, alignment_bytes=4
        )
        arg_contact_history_control_view: GMemWrite[I32] = GMemWrite(
            arg_contact_history_control, alignment_bytes=4
        )
        arg_contact_history_previous_view: GMemWrite[I32] = GMemWrite(
            arg_contact_history_previous, alignment_bytes=4
        )
        arg_contact_history_rows_view: GMemRead[I32] = GMemRead(
            arg_contact_history_rows, alignment_bytes=4
        )
        arg_contact_history_state_view: GMemReadWrite[F32] = GMemReadWrite(
            arg_contact_history_state, alignment_bytes=4
        )
        arg_contact_inputs_view: GMemRead[F32] = GMemRead(
            arg_contact_inputs, alignment_bytes=4
        )
        arg_integration_displacement_view: GMemWrite[F32] = GMemWrite(
            arg_integration_displacement, alignment_bytes=4
        )
        arg_integration_factors_view: GMemWrite[F32] = GMemWrite(
            arg_integration_factors, alignment_bytes=4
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
        arg_integration_status_view: GMemReadWrite[I32] = GMemReadWrite(
            arg_integration_status, alignment_bytes=4
        )
        arg_body_pose_view: GMemRead[F32] | None = None
        if cutlass.const_expr(self.spec.analytic):
            assert arg_body_pose is not None
            arg_body_pose_view = GMemRead(arg_body_pose, alignment_bytes=4)
            pose_extent = cute.size(arg_body_pose, mode=[2])
        arg_body_prior_view: GMemRead[F32] | None = None
        if cutlass.const_expr(self.spec.analytic):
            assert arg_body_prior is not None
            arg_body_prior_view = GMemRead(arg_body_prior, alignment_bytes=4)
            prior_extent = cute.size(arg_body_prior, mode=[2])
        flags = StatusFlags(
            OwnerSpec(),
            arg_integration_status.iterator,
            cutlass.Int64(arg_integration_status.stride[0]),
        )
        plane_scalars = PlaneScalars(self.spec, arg_integration_scalars)
        completion = PlaneCompletion(
            PlaneCompletionSpec(self.spec.analytic),
            arg_integration_integers_view,
            plane_scalars.view,
            arg_complete_plane_active_view,
            arg_complete_plane_previous_normals_view,
            arg_complete_plane_recovered_view,
            arg_complete_plane_state_view,
            arg_complete_plane_table_view,
            arg_body_pose_view,
            arg_body_prior_view,
            planes,
            pose_extent,
            prior_extent,
            flags,
        )
        self.kernel(
            arg_complete_cursor_view,
            arg_complete_degrees_view,
            arg_complete_local_error_view,
            arg_complete_plane_counts_view,
            arg_contact_history_control_view,
            arg_contact_history_previous_view,
            arg_contact_history_rows_view,
            arg_contact_history_state_view,
            arg_contact_inputs_view,
            arg_integration_displacement_view,
            arg_integration_factors_view,
            arg_integration_integers_view,
            arg_integration_positions_view,
            arg_integration_scalars_view,
            arg_integration_status_view,
            completion,
            flags,
            vertices,
            capacity,
            threads,
        ).launch(
            grid=(worlds, 1, 1),
            block=(threads, 1, 1),
            smem=4 * (threads // 32),
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        arg_complete_cursor: GMemWrite[I32],
        arg_complete_degrees: GMemWrite[I32],
        arg_complete_local_error: GMemRead[I32],
        arg_complete_plane_counts: GMemWrite[I32],
        arg_contact_history_control: GMemWrite[I32],
        arg_contact_history_previous: GMemWrite[I32],
        arg_contact_history_rows: GMemRead[I32],
        arg_contact_history_state: GMemReadWrite[F32],
        arg_contact_inputs: GMemRead[F32],
        arg_integration_displacement: GMemWrite[F32],
        arg_integration_factors: GMemWrite[F32],
        arg_integration_integers: GMemRead[I32],
        arg_integration_positions: GMemRead[F32],
        arg_integration_scalars: GMemReadWrite[F32],
        arg_integration_status: GMemReadWrite[I32],
        completion: PlaneCompletion,
        flags: StatusFlags[OwnerSpec],
        vertices: Int32,
        capacity: Int32,
        threads: Int32,
    ) -> None:
        world = cute.arch.block_idx()[0]
        vertex = cute.arch.thread_idx()[0]
        live_count = cutlass.Int32(0)
        if vertex < vertices:
            if vertex == 0:
                if arg_complete_local_error.load(0) != 0:
                    flags.set(world, cutlass.Int32(2))
                arg_complete_degrees.store(0, (world, vertices))
            position = cute.make_rmem_tensor(cute.make_layout((3,)), cutlass.Float32)
            for k in cutlass.range_constexpr(3):
                position[k] = arg_integration_positions.load((world, vertex, k))
            arg_integration_factors.store(1.0, (world, vertex))
            live = cute.make_rmem_tensor(cute.make_layout((1,)), cutlass.Int32)
            completion.complete(False, position, cutlass.Int32(vertex), world, live)
            live_count = live[0]
            for k in cutlass.range_constexpr(3):
                reference = arg_integration_integers.load((0, Field.reference))
                arg_integration_scalars.store(
                    position[k], (world, reference + 3 * vertex + k)
                )
                arg_integration_displacement.store(0.0, (world, vertex, k))
            arg_complete_degrees.store(0, (world, vertex))
            arg_complete_cursor.store(0, (world, vertex))
        for level in cutlass.range_constexpr(5):
            live_count += cute.arch.shuffle_sync_down(live_count, 16 >> level)
        live = cute.make_tensor(
            cute.arch.get_dyn_smem(cutlass.Int32), cute.make_layout((threads // 32,))
        )
        with PlaneCountWorkspace(self.spec, live) as workspace:
            with workspace.produce_stage() as dst:
                if vertex % 32 == 0:
                    dst.store(live_count, vertex // 32)
            cute.arch.sync_threads()
            with workspace.consume_stage() as src:
                if vertex == 0:
                    total = cutlass.Int32(0)
                    for warp in cutlass.range(threads // 32):
                        total += src.as_read_view().load(warp)
                    arg_complete_plane_counts.store(total, world)
                    arg_contact_history_control.store(
                        min(arg_integration_status.load((world, 1)), capacity),
                        (world, 1),
                    )
        cute.arch.sync_threads()
        count = min(arg_integration_status.load((world, 1)), capacity)
        for step in cutlass.range(cute.ceil_div(count, threads)):
            row = step * threads + vertex
            if row < count:
                finish_point(
                    world,
                    row,
                    arg_contact_history_previous,
                    arg_contact_history_rows,
                    arg_contact_history_state,
                    arg_contact_inputs,
                    flags,
                )
