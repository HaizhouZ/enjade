"""One warp per job, scanning VT/analytic and EE queues from opposite ends."""

from cutlass.cute import Int32
from kCuteDSL.aot import AotSpec, SymbolicTensorSpec, SymDim, aot_kernel, variants
from kCuteDSL.core import CuteKernel, GMemRead, GMemReadWrite, GMemWrite, LaunchConfig
from kCuteDSL.dsl import cute, cutlass
from kCuteDSL.types import F32, I32, CuteStreamLike, CuteTensorLike

from enjade.backend.device.spec import Addressable
from enjade.backend.views.components import BorrowedIntegers
from enjade.solver.hybrid_dat.refinement.components import StepMinimum
from enjade.solver.hybrid_dat.scan.common import emit_pair
from enjade.solver.hybrid_dat.scan.components import ActiveSlots, ScanCounters, ScanRows
from enjade.solver.hybrid_dat.scan.spec import ScanExtents, ScanSpec


@aot_kernel("contact_dat_refine_scan_geometry")
@variants(
    ScanSpec(0, False, False, False),
    ScanSpec(1, False, False, False),
    ScanSpec(0, True, False, False),
    ScanSpec(0, True, True, False),
    ScanSpec(0, True, False, True),
    ScanSpec(0, True, True, True),
)
class ScanGeometryKernel(CuteKernel[ScanSpec]):
    @classmethod
    def default_spec(cls) -> ScanSpec:
        return ScanSpec(0, False, False, False)

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="scan_geometry",
            tensors=(
                SymbolicTensorSpec(
                    "arg_body_anchor",
                    "float32",
                    (
                        SymDim("arg_body_anchor_d0"),
                        SymDim("arg_body_anchor_d1"),
                        SymDim("arg_body_anchor_d2"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_body_curve",
                    "float32",
                    (
                        SymDim("arg_body_curve_d0"),
                        SymDim("arg_body_curve_d1"),
                        SymDim("arg_body_curve_d2"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_body_motion",
                    "float32",
                    (
                        SymDim("arg_body_motion_d0"),
                        SymDim("arg_body_motion_d1"),
                        SymDim("arg_body_motion_d2"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_candidates_Active",
                    "int32",
                    (
                        SymDim("arg_candidates_Active_d0"),
                        SymDim("arg_candidates_Active_d1"),
                    ),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_candidates_Coefficients",
                    "float32",
                    (
                        SymDim("arg_candidates_Coefficients_d0"),
                        SymDim("arg_candidates_Coefficients_d1"),
                        SymDim("arg_candidates_Coefficients_d2"),
                    ),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_candidates_Geometry",
                    "float32",
                    (
                        SymDim("arg_candidates_Geometry_d0"),
                        SymDim("arg_candidates_Geometry_d1"),
                        SymDim("arg_candidates_Geometry_d2"),
                    ),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_candidates_I",
                    "int32",
                    (
                        SymDim("arg_candidates_I_d0"),
                        SymDim("arg_candidates_I_d1"),
                    ),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_integration_displacement",
                    "float32",
                    (
                        SymDim("arg_integration_displacement_d0"),
                        SymDim("arg_integration_displacement_d1"),
                        SymDim("arg_integration_displacement_d2"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_integration_positions",
                    "float32",
                    (
                        SymDim("arg_integration_positions_d0"),
                        SymDim("arg_integration_positions_d1"),
                        SymDim("arg_integration_positions_d2"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_integration_scalars",
                    "float32",
                    (
                        SymDim("arg_integration_scalars_d0"),
                        SymDim("arg_integration_scalars_d1"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_integration_settings",
                    "float32",
                    (
                        SymDim("arg_integration_settings_d0"),
                        SymDim("arg_integration_settings_d1"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_iteration_Previous",
                    "float32",
                    (
                        SymDim("arg_iteration_Previous_d0"),
                        SymDim("arg_iteration_Previous_d1"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_search_data_Queue",
                    "int32",
                    (
                        SymDim("arg_search_data_Queue_d0"),
                        SymDim("arg_search_data_Queue_d1"),
                        SymDim("arg_search_data_Queue_d2"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_search_data_Sizes",
                    "int32",
                    (
                        SymDim("arg_search_data_Sizes_d0"),
                        SymDim("arg_search_data_Sizes_d1"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_search_data_search_motion",
                    "float32",
                    (
                        SymDim("arg_search_data_search_motion_d0"),
                        SymDim("arg_search_data_search_motion_d1"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_candidates_ActiveCount",
                    "int32",
                    (SymDim("arg_candidates_ActiveCount_d0"),),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_integration_status",
                    "int32",
                    (
                        SymDim("arg_integration_status_d0"),
                        SymDim("arg_integration_status_d1"),
                    ),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_iteration_Next",
                    "float32",
                    (
                        SymDim("arg_iteration_Next_d0"),
                        SymDim("arg_iteration_Next_d1"),
                    ),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
            ),
            enable_tvm_ffi=False,
        )

    def launch_config(self, jobs: int, worlds: int = 1) -> LaunchConfig:
        assert jobs > 0 and worlds > 0
        return LaunchConfig(grid=(jobs, worlds, 1), block=(32, 1, 1))

    @cute.jit
    def launch(
        self,
        arg_body_anchor: CuteTensorLike,
        arg_body_curve: CuteTensorLike,
        arg_body_motion: CuteTensorLike,
        arg_candidates_Active: CuteTensorLike,
        arg_candidates_Coefficients: CuteTensorLike,
        arg_candidates_Geometry: CuteTensorLike,
        arg_candidates_I: Addressable,
        arg_integration_displacement: CuteTensorLike,
        arg_integration_positions: CuteTensorLike,
        arg_integration_scalars: CuteTensorLike,
        arg_integration_settings: CuteTensorLike,
        arg_iteration_Previous: CuteTensorLike,
        arg_search_data_Queue: CuteTensorLike,
        arg_search_data_Sizes: CuteTensorLike,
        arg_search_data_search_motion: CuteTensorLike,
        arg_candidates_ActiveCount: Addressable,
        arg_integration_status: Addressable,
        arg_iteration_Next: Addressable,
        predict: Int32,
        compact: Int32,
        jobs: Int32,
        stream: CuteStreamLike,
    ) -> None:
        arg_body_anchor_view: GMemRead[F32] = GMemRead(
            arg_body_anchor, alignment_bytes=4
        )
        arg_body_curve_view: GMemRead[F32] = GMemRead(arg_body_curve, alignment_bytes=4)
        arg_body_motion_view: GMemRead[F32] = GMemRead(
            arg_body_motion, alignment_bytes=4
        )
        arg_candidates_Active_view: GMemWrite[I32] = GMemWrite(
            arg_candidates_Active, alignment_bytes=4
        )
        arg_candidates_Coefficients_view: GMemWrite[F32] = GMemWrite(
            arg_candidates_Coefficients, alignment_bytes=4
        )
        arg_candidates_Geometry_view: GMemWrite[F32] = GMemWrite(
            arg_candidates_Geometry, alignment_bytes=4
        )
        arg_candidates_I_view: GMemReadWrite[I32] = GMemReadWrite(
            arg_candidates_I, alignment_bytes=4
        )
        arg_integration_displacement_view: GMemRead[F32] = GMemRead(
            arg_integration_displacement, alignment_bytes=4
        )
        arg_integration_positions_view: GMemRead[F32] = GMemRead(
            arg_integration_positions, alignment_bytes=4
        )
        arg_integration_scalars_view: GMemRead[F32] = GMemRead(
            arg_integration_scalars, alignment_bytes=4
        )
        arg_integration_settings_view: GMemRead[F32] = GMemRead(
            arg_integration_settings, alignment_bytes=4
        )
        arg_iteration_Previous_view: GMemRead[F32] = GMemRead(
            arg_iteration_Previous, alignment_bytes=4
        )
        arg_search_data_Queue_view: GMemRead[I32] = GMemRead(
            arg_search_data_Queue, alignment_bytes=4
        )
        arg_search_data_Sizes_view: GMemRead[I32] = GMemRead(
            arg_search_data_Sizes, alignment_bytes=4
        )
        arg_search_data_search_motion_view: GMemRead[F32] = GMemRead(
            arg_search_data_search_motion, alignment_bytes=4
        )
        active: GMemReadWrite[I32] = GMemReadWrite(
            ActiveSlots(self.spec, arg_candidates_ActiveCount), alignment_bytes=4
        )
        counters: GMemReadWrite[I32] = GMemReadWrite(
            ScanCounters(self.spec, arg_integration_status), alignment_bytes=4
        )
        arg_iteration_Next_view: GMemWrite[F32] = GMemWrite(
            StepMinimum(self.spec, arg_iteration_Next), alignment_bytes=4
        )
        rows = ScanRows(self.spec, counters, active, arg_candidates_I)
        self.kernel(
            arg_body_anchor_view,
            arg_body_curve_view,
            arg_body_motion_view,
            arg_candidates_Active_view,
            arg_candidates_Coefficients_view,
            arg_candidates_Geometry_view,
            arg_candidates_I_view,
            arg_integration_displacement_view,
            arg_integration_positions_view,
            arg_integration_scalars_view,
            arg_integration_settings_view,
            arg_iteration_Previous_view,
            arg_search_data_Queue_view,
            arg_search_data_Sizes_view,
            arg_search_data_search_motion_view,
            arg_iteration_Next_view,
            rows,
            predict,
            compact,
            cute.size(arg_search_data_Queue, mode=[1]),
            cute.size(arg_integration_displacement, mode=[1]),
            cute.size(arg_iteration_Previous, mode=[1]),
            cute.size(arg_candidates_Geometry, mode=[1]),
            cute.size(arg_body_anchor, mode=[1]),
            cute.size(arg_body_anchor, mode=[2]),
            cute.size(arg_body_motion, mode=[2]),
        ).launch(
            grid=(jobs, cute.size(arg_integration_status, mode=[0]), 1),
            block=(32, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        arg_body_anchor: GMemRead[F32],
        arg_body_curve: GMemRead[F32],
        arg_body_motion: GMemRead[F32],
        arg_candidates_Active: GMemWrite[I32],
        arg_candidates_Coefficients: GMemWrite[F32],
        arg_candidates_Geometry: GMemWrite[F32],
        arg_candidates_I: GMemReadWrite[I32],
        arg_integration_displacement: GMemRead[F32],
        arg_integration_positions: GMemRead[F32],
        arg_integration_scalars: GMemRead[F32],
        arg_integration_settings: GMemRead[F32],
        arg_iteration_Previous: GMemRead[F32],
        arg_search_data_Queue: GMemRead[I32],
        arg_search_data_Sizes: GMemRead[I32],
        arg_search_data_search_motion: GMemRead[F32],
        arg_iteration_Next: GMemWrite[F32],
        arg_integration_status: ScanRows,
        predict: Int32,
        compact: Int32,
        queue_size: Int32,
        vertices: Int32,
        owners: Int32,
        capacity: Int32,
        bodies: Int32,
        width: Int32,
        motion_width: Int32,
    ) -> None:
        metadata: GMemRead[I32] = GMemRead(
            BorrowedIntegers(self.spec, arg_candidates_I), alignment_bytes=4
        )
        kind = self.spec.kind
        analytic = self.spec.analytic
        mesh_support = self.spec.mesh_support
        extended = self.spec.extended
        ext = ScanExtents(vertices, owners, capacity, bodies, width, motion_width)
        block, world, _ = cute.arch.block_idx()
        queue = arg_search_data_Queue.slice((world, None, None))
        start = block * 32 + cute.arch.thread_idx()[0]
        for slot in cutlass.range(
            start,
            arg_search_data_Sizes.load((world, kind)),
            cute.arch.grid_dim()[0] * 32,
        ):
            source = slot if kind == 0 else queue_size - 1 - slot
            emit_pair(
                world,
                kind,
                queue.load((source, 0)),
                queue.load((source, 1)),
                analytic,
                mesh_support,
                extended,
                predict,
                compact,
                arg_body_anchor=arg_body_anchor,
                arg_body_curve=arg_body_curve,
                arg_body_motion=arg_body_motion,
                arg_candidates_Active=arg_candidates_Active,
                arg_candidates_Coefficients=arg_candidates_Coefficients,
                arg_candidates_Geometry=arg_candidates_Geometry,
                arg_candidates_I=metadata,
                arg_integration_displacement=arg_integration_displacement,
                arg_integration_positions=arg_integration_positions,
                arg_integration_scalars=arg_integration_scalars,
                arg_integration_settings=arg_integration_settings,
                arg_integration_status=arg_integration_status,
                arg_iteration_Next=arg_iteration_Next,
                arg_iteration_Previous=arg_iteration_Previous,
                arg_search_data_search_motion=arg_search_data_search_motion,
                ext=ext,
            )
