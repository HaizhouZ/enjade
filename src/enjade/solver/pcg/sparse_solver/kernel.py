"""Cooperative and packed sparse BSR PCG specializations."""

from cutlass.cute import Boolean, Float32, Int32
from kCuteDSL.aot import AotSpec, SymbolicTensorSpec, SymDim, aot_kernel, variants
from kCuteDSL.core import CuteKernel, GMemRead, GMemReadWrite, GMemWrite, LaunchConfig
from kCuteDSL.dsl import cute, cutlass
from kCuteDSL.types import F32, I32, CuteStreamLike, CuteTensorLike

from enjade.backend.device.spec import Addressable
from enjade.solver.pcg.sparse_solver.common import solve_cooperative, solve_packed
from enjade.solver.pcg.sparse_solver.components import SparseState
from enjade.solver.pcg.sparse_solver.spec import (
    PACKED_WORDS,
    PARTITION_THREADS,
    AdaptiveHopLargeSpec,
    MultihopSpec,
    PackedSpec,
    PcgSpec,
)


@aot_kernel("solver_pcg_pcg")
@variants(PcgSpec(6), PcgSpec(12))
class PcgKernel(CuteKernel[PcgSpec]):
    @classmethod
    def default_spec(cls) -> PcgSpec:
        return PcgSpec(6)

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="solver_pcg_pcg",
            tensors=(
                SymbolicTensorSpec(
                    "assembly_bounds",
                    "int32",
                    (SymDim("assembly_bounds0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "assembly_rhs",
                    "float32",
                    (SymDim("assembly_rhs0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "history_data",
                    "float32",
                    (
                        SymDim("history_data0"),
                        SymDim("history_data1"),
                        SymDim("history_data2"),
                    ),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "assembly_solution",
                    "float32",
                    (
                        SymDim("assembly_solution0"),
                        SymDim("assembly_solution1"),
                        SymDim("assembly_solution2"),
                    ),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "workspace_residual",
                    "float32",
                    (
                        SymDim("workspace_residual0"),
                        SymDim("workspace_residual1"),
                        SymDim("workspace_residual2"),
                    ),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "workspace_work",
                    "float32",
                    (
                        SymDim("workspace_work0"),
                        SymDim("workspace_work1"),
                        SymDim("workspace_work2"),
                    ),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "assembly_diagnostic",
                    "int32",
                    (SymDim("assembly_diagnostic0"), SymDim("assembly_diagnostic1")),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "assembly_cache_control",
                    "int32",
                    (SymDim("assembly_cache_control0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "assembly_rows",
                    "int32",
                    (SymDim("assembly_rows0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "assembly_unit_start",
                    "int32",
                    (SymDim("assembly_unit_start0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "assembly_unit_size",
                    "int32",
                    (SymDim("assembly_unit_size0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "assembly_metadata",
                    "int32",
                    (SymDim("assembly_metadata0"), SymDim("assembly_metadata1")),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "assembly_coefficients",
                    "float32",
                    (SymDim("assembly_coefficients0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "assembly_inverse",
                    "float32",
                    (SymDim("assembly_inverse0"), SymDim("assembly_inverse1")),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "workspace_exchange",
                    "float32",
                    (SymDim("workspace_exchange0"),),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "soft_result",
                    "float32",
                    (SymDim("soft_result0"), SymDim("soft_result1")),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "assembly_body_basis",
                    "float32",
                    (
                        SymDim("assembly_body_basis0"),
                        SymDim("assembly_body_basis1"),
                        SymDim("assembly_body_basis2"),
                        SymDim("assembly_body_basis3"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                    optional=True,
                    enabled=self.spec.precondition_width == 12,
                ),
                SymbolicTensorSpec(
                    "assembly_body_direction",
                    "float32",
                    (
                        SymDim("assembly_body_direction0"),
                        SymDim("assembly_body_direction1"),
                        SymDim("assembly_body_direction2"),
                    ),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                    optional=True,
                    enabled=self.spec.precondition_width == 12,
                ),
            ),
            enable_tvm_ffi=False,
        )

    def launch_config(self, blocks: int, cache_blocks: int) -> LaunchConfig:
        assert blocks > 0 and cache_blocks >= 0
        return LaunchConfig(
            grid=(blocks, 1, 1),
            block=(288, 1, 1),
            smem_bytes=512 * 4 + (9 * 4 + 4) * cache_blocks,
        )

    @cute.jit
    def launch(
        self,
        assembly_bounds: CuteTensorLike,
        assembly_rhs: CuteTensorLike,
        history_data: Addressable,
        assembly_solution: Addressable,
        workspace_residual: Addressable,
        workspace_work: CuteTensorLike,
        assembly_diagnostic: Addressable,
        assembly_cache_control: CuteTensorLike,
        assembly_rows: CuteTensorLike,
        assembly_unit_start: CuteTensorLike,
        assembly_unit_size: CuteTensorLike,
        assembly_metadata: CuteTensorLike,
        assembly_coefficients: Addressable,
        assembly_inverse: CuteTensorLike,
        workspace_exchange: CuteTensorLike,
        soft_result: CuteTensorLike,
        assembly_body_basis: CuteTensorLike | None,
        assembly_body_direction: CuteTensorLike | None,
        inner: Int32,
        residual_forwarding: Boolean,
        solver_soft: Int32,
        cache_blocks: Int32,
        stream: CuteStreamLike,
    ) -> None:
        blocks = cutlass.Int32(cute.size(assembly_bounds, mode=[0]) - 1)
        dofs = cutlass.Int32(cute.size(assembly_rhs, mode=[0]))
        exchange_count = cutlass.Int32(cute.size(workspace_exchange, mode=[0]))
        coefficient_ptr = assembly_coefficients.iterator
        diagnostic_ptr = assembly_diagnostic.iterator
        history_data = cute.make_tensor(
            history_data.iterator, cute.make_layout((dofs,))
        )
        assembly_solution = cute.make_tensor(
            assembly_solution.iterator, cute.make_layout((dofs,))
        )
        workspace_residual = cute.make_tensor(
            workspace_residual.iterator, cute.make_layout((dofs,))
        )
        assembly_bounds_view: GMemRead[I32] = GMemRead(
            assembly_bounds, alignment_bytes=4
        )
        assembly_rhs_view: GMemRead[F32] = GMemRead(assembly_rhs, alignment_bytes=4)
        history_data_view: GMemReadWrite[F32] = GMemReadWrite(
            history_data, alignment_bytes=4
        )
        assembly_solution_view: GMemReadWrite[F32] = GMemReadWrite(
            assembly_solution, alignment_bytes=4
        )
        workspace_residual_view: GMemReadWrite[F32] = GMemReadWrite(
            workspace_residual, alignment_bytes=4
        )
        workspace_work_view: GMemReadWrite[F32] = GMemReadWrite(
            workspace_work, alignment_bytes=4
        )
        assembly_diagnostic_view: GMemReadWrite[I32] = GMemReadWrite(
            assembly_diagnostic, alignment_bytes=4
        )
        assembly_cache_control_view: GMemRead[I32] = GMemRead(
            assembly_cache_control, alignment_bytes=4
        )
        assembly_rows_view: GMemRead[I32] = GMemRead(assembly_rows, alignment_bytes=4)
        assembly_unit_start_view: GMemRead[I32] = GMemRead(
            assembly_unit_start, alignment_bytes=4
        )
        assembly_unit_size_view: GMemRead[I32] = GMemRead(
            assembly_unit_size, alignment_bytes=4
        )
        assembly_metadata_view: GMemRead[I32] = GMemRead(
            assembly_metadata, alignment_bytes=4
        )
        assembly_coefficients_view: GMemRead[F32] = GMemRead(
            assembly_coefficients, alignment_bytes=4
        )
        assembly_inverse_view: GMemRead[F32] = GMemRead(
            assembly_inverse, alignment_bytes=4
        )
        workspace_exchange_view: GMemReadWrite[F32] = GMemReadWrite(
            workspace_exchange, alignment_bytes=4
        )
        soft_result_view: GMemWrite[F32] = GMemWrite(soft_result, alignment_bytes=4)
        assembly_body_basis_view: GMemRead[F32] | None = None
        if cutlass.const_expr(self.spec.precondition_width == 12):
            assert assembly_body_basis is not None
            assembly_body_basis_view = GMemRead(assembly_body_basis, alignment_bytes=4)
        assembly_body_direction_view: GMemWrite[F32] | None = None
        if cutlass.const_expr(self.spec.precondition_width == 12):
            assert assembly_body_direction is not None
            assembly_body_direction_view = GMemWrite(
                assembly_body_direction, alignment_bytes=4
            )
        hop_index_view: GMemRead[I32] | None = None
        hop_values_view: GMemReadWrite[F32] | None = None
        record_view: GMemReadWrite[I32] | None = None
        tolerance2 = cutlass.Float32(0)
        a = SparseState(
            self.spec,
            assembly_bounds_view,
            assembly_rhs_view,
            history_data_view,
            assembly_solution_view,
            workspace_residual_view,
            workspace_work_view,
            assembly_diagnostic_view,
            assembly_cache_control_view,
            assembly_rows_view,
            assembly_unit_start_view,
            assembly_unit_size_view,
            assembly_metadata_view,
            assembly_coefficients_view,
            assembly_inverse_view,
            workspace_exchange_view,
            soft_result_view,
            assembly_body_basis_view,
            assembly_body_direction_view,
            hop_index_view,
            hop_values_view,
            record_view,
            inner,
            residual_forwarding,
            solver_soft,
            cache_blocks,
            tolerance2,
            blocks,
            dofs,
            exchange_count,
            coefficient_ptr,
            diagnostic_ptr,
        )
        occupancy = 0
        self.kernel(a).launch(
            grid=(blocks, 1, 1),
            block=(288, 1, 1),
            smem=512 * 4 + (9 * 4 + 4) * cache_blocks,
            cooperative=True,
            min_blocks_per_mp=occupancy,
            preferred_smem_carveout=100 if occupancy else None,
            stream=stream,
        )

    @cute.kernel
    def kernel(self, a: SparseState) -> None:
        solve_cooperative(a, self.spec.precondition_width, 0, 0, False, False)


@aot_kernel("solver_pcg_adaptive")
@variants(PcgSpec(6), PcgSpec(12))
class AdaptiveKernel(CuteKernel[PcgSpec]):
    @classmethod
    def default_spec(cls) -> PcgSpec:
        return PcgSpec(6)

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="solver_pcg_adaptive",
            tensors=(
                SymbolicTensorSpec(
                    "assembly_bounds",
                    "int32",
                    (SymDim("assembly_bounds0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "assembly_rhs",
                    "float32",
                    (SymDim("assembly_rhs0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "history_data",
                    "float32",
                    (
                        SymDim("history_data0"),
                        SymDim("history_data1"),
                        SymDim("history_data2"),
                    ),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "assembly_solution",
                    "float32",
                    (
                        SymDim("assembly_solution0"),
                        SymDim("assembly_solution1"),
                        SymDim("assembly_solution2"),
                    ),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "workspace_residual",
                    "float32",
                    (
                        SymDim("workspace_residual0"),
                        SymDim("workspace_residual1"),
                        SymDim("workspace_residual2"),
                    ),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "workspace_work",
                    "float32",
                    (
                        SymDim("workspace_work0"),
                        SymDim("workspace_work1"),
                        SymDim("workspace_work2"),
                    ),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "assembly_diagnostic",
                    "int32",
                    (SymDim("assembly_diagnostic0"), SymDim("assembly_diagnostic1")),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "assembly_cache_control",
                    "int32",
                    (SymDim("assembly_cache_control0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "assembly_rows",
                    "int32",
                    (SymDim("assembly_rows0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "assembly_unit_start",
                    "int32",
                    (SymDim("assembly_unit_start0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "assembly_unit_size",
                    "int32",
                    (SymDim("assembly_unit_size0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "assembly_metadata",
                    "int32",
                    (SymDim("assembly_metadata0"), SymDim("assembly_metadata1")),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "assembly_coefficients",
                    "float32",
                    (SymDim("assembly_coefficients0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "assembly_inverse",
                    "float32",
                    (SymDim("assembly_inverse0"), SymDim("assembly_inverse1")),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "workspace_exchange",
                    "float32",
                    (SymDim("workspace_exchange0"),),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "soft_result",
                    "float32",
                    (SymDim("soft_result0"), SymDim("soft_result1")),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "assembly_body_basis",
                    "float32",
                    (
                        SymDim("assembly_body_basis0"),
                        SymDim("assembly_body_basis1"),
                        SymDim("assembly_body_basis2"),
                        SymDim("assembly_body_basis3"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                    optional=True,
                    enabled=self.spec.precondition_width == 12,
                ),
                SymbolicTensorSpec(
                    "assembly_body_direction",
                    "float32",
                    (
                        SymDim("assembly_body_direction0"),
                        SymDim("assembly_body_direction1"),
                        SymDim("assembly_body_direction2"),
                    ),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                    optional=True,
                    enabled=self.spec.precondition_width == 12,
                ),
                SymbolicTensorSpec(
                    "record",
                    "int32",
                    (SymDim("record0"),),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
            ),
            enable_tvm_ffi=False,
        )

    def launch_config(self, blocks: int, cache_blocks: int) -> LaunchConfig:
        assert blocks > 0 and cache_blocks >= 0
        return LaunchConfig(
            grid=(blocks, 1, 1),
            block=(288, 1, 1),
            smem_bytes=512 * 4 + (9 * 4 + 4) * cache_blocks,
        )

    @cute.jit
    def launch(
        self,
        assembly_bounds: CuteTensorLike,
        assembly_rhs: CuteTensorLike,
        history_data: Addressable,
        assembly_solution: Addressable,
        workspace_residual: Addressable,
        workspace_work: CuteTensorLike,
        assembly_diagnostic: Addressable,
        assembly_cache_control: CuteTensorLike,
        assembly_rows: CuteTensorLike,
        assembly_unit_start: CuteTensorLike,
        assembly_unit_size: CuteTensorLike,
        assembly_metadata: CuteTensorLike,
        assembly_coefficients: Addressable,
        assembly_inverse: CuteTensorLike,
        workspace_exchange: CuteTensorLike,
        soft_result: CuteTensorLike,
        assembly_body_basis: CuteTensorLike | None,
        assembly_body_direction: CuteTensorLike | None,
        inner: Int32,
        residual_forwarding: Boolean,
        solver_soft: Int32,
        cache_blocks: Int32,
        record: CuteTensorLike,
        tolerance2: Float32,
        stream: CuteStreamLike,
    ) -> None:
        blocks = cutlass.Int32(cute.size(assembly_bounds, mode=[0]) - 1)
        dofs = cutlass.Int32(cute.size(assembly_rhs, mode=[0]))
        exchange_count = cutlass.Int32(cute.size(workspace_exchange, mode=[0]))
        coefficient_ptr = assembly_coefficients.iterator
        diagnostic_ptr = assembly_diagnostic.iterator
        history_data = cute.make_tensor(
            history_data.iterator, cute.make_layout((dofs,))
        )
        assembly_solution = cute.make_tensor(
            assembly_solution.iterator, cute.make_layout((dofs,))
        )
        workspace_residual = cute.make_tensor(
            workspace_residual.iterator, cute.make_layout((dofs,))
        )
        assembly_bounds_view: GMemRead[I32] = GMemRead(
            assembly_bounds, alignment_bytes=4
        )
        assembly_rhs_view: GMemRead[F32] = GMemRead(assembly_rhs, alignment_bytes=4)
        history_data_view: GMemReadWrite[F32] = GMemReadWrite(
            history_data, alignment_bytes=4
        )
        assembly_solution_view: GMemReadWrite[F32] = GMemReadWrite(
            assembly_solution, alignment_bytes=4
        )
        workspace_residual_view: GMemReadWrite[F32] = GMemReadWrite(
            workspace_residual, alignment_bytes=4
        )
        workspace_work_view: GMemReadWrite[F32] = GMemReadWrite(
            workspace_work, alignment_bytes=4
        )
        assembly_diagnostic_view: GMemReadWrite[I32] = GMemReadWrite(
            assembly_diagnostic, alignment_bytes=4
        )
        assembly_cache_control_view: GMemRead[I32] = GMemRead(
            assembly_cache_control, alignment_bytes=4
        )
        assembly_rows_view: GMemRead[I32] = GMemRead(assembly_rows, alignment_bytes=4)
        assembly_unit_start_view: GMemRead[I32] = GMemRead(
            assembly_unit_start, alignment_bytes=4
        )
        assembly_unit_size_view: GMemRead[I32] = GMemRead(
            assembly_unit_size, alignment_bytes=4
        )
        assembly_metadata_view: GMemRead[I32] = GMemRead(
            assembly_metadata, alignment_bytes=4
        )
        assembly_coefficients_view: GMemRead[F32] = GMemRead(
            assembly_coefficients, alignment_bytes=4
        )
        assembly_inverse_view: GMemRead[F32] = GMemRead(
            assembly_inverse, alignment_bytes=4
        )
        workspace_exchange_view: GMemReadWrite[F32] = GMemReadWrite(
            workspace_exchange, alignment_bytes=4
        )
        soft_result_view: GMemWrite[F32] = GMemWrite(soft_result, alignment_bytes=4)
        assembly_body_basis_view: GMemRead[F32] | None = None
        if cutlass.const_expr(self.spec.precondition_width == 12):
            assert assembly_body_basis is not None
            assembly_body_basis_view = GMemRead(assembly_body_basis, alignment_bytes=4)
        assembly_body_direction_view: GMemWrite[F32] | None = None
        if cutlass.const_expr(self.spec.precondition_width == 12):
            assert assembly_body_direction is not None
            assembly_body_direction_view = GMemWrite(
                assembly_body_direction, alignment_bytes=4
            )
        record_view: GMemReadWrite[I32] = GMemReadWrite(record, alignment_bytes=4)
        hop_index_view: GMemRead[I32] | None = None
        hop_values_view: GMemReadWrite[F32] | None = None
        a = SparseState(
            self.spec,
            assembly_bounds_view,
            assembly_rhs_view,
            history_data_view,
            assembly_solution_view,
            workspace_residual_view,
            workspace_work_view,
            assembly_diagnostic_view,
            assembly_cache_control_view,
            assembly_rows_view,
            assembly_unit_start_view,
            assembly_unit_size_view,
            assembly_metadata_view,
            assembly_coefficients_view,
            assembly_inverse_view,
            workspace_exchange_view,
            soft_result_view,
            assembly_body_basis_view,
            assembly_body_direction_view,
            hop_index_view,
            hop_values_view,
            record_view,
            inner,
            residual_forwarding,
            solver_soft,
            cache_blocks,
            tolerance2,
            blocks,
            dofs,
            exchange_count,
            coefficient_ptr,
            diagnostic_ptr,
        )
        occupancy = 0
        self.kernel(a).launch(
            grid=(blocks, 1, 1),
            block=(288, 1, 1),
            smem=512 * 4 + (9 * 4 + 4) * cache_blocks,
            cooperative=True,
            min_blocks_per_mp=occupancy,
            preferred_smem_carveout=100 if occupancy else None,
            stream=stream,
        )

    @cute.kernel
    def kernel(self, a: SparseState) -> None:
        solve_cooperative(a, self.spec.precondition_width, 0, 0, True, False)


@aot_kernel("solver_pcg_multihop")
@variants(
    MultihopSpec(6, 0, 7),
    MultihopSpec(6, 0, 10),
    MultihopSpec(6, 24, 7),
    MultihopSpec(6, 24, 10),
    MultihopSpec(12, 0, 7),
    MultihopSpec(12, 0, 10),
    MultihopSpec(12, 24, 7),
    MultihopSpec(12, 24, 10),
    MultihopSpec(6, 12, 7),
)
class MultihopKernel(CuteKernel[MultihopSpec]):
    @classmethod
    def default_spec(cls) -> MultihopSpec:
        return MultihopSpec(6, 0, 7)

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="solver_pcg_multihop",
            tensors=(
                SymbolicTensorSpec(
                    "assembly_bounds",
                    "int32",
                    (SymDim("assembly_bounds0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "assembly_rhs",
                    "float32",
                    (SymDim("assembly_rhs0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "history_data",
                    "float32",
                    (
                        SymDim("history_data0"),
                        SymDim("history_data1"),
                        SymDim("history_data2"),
                    ),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "assembly_solution",
                    "float32",
                    (
                        SymDim("assembly_solution0"),
                        SymDim("assembly_solution1"),
                        SymDim("assembly_solution2"),
                    ),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "workspace_residual",
                    "float32",
                    (
                        SymDim("workspace_residual0"),
                        SymDim("workspace_residual1"),
                        SymDim("workspace_residual2"),
                    ),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "workspace_work",
                    "float32",
                    (
                        SymDim("workspace_work0"),
                        SymDim("workspace_work1"),
                        SymDim("workspace_work2"),
                    ),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "assembly_diagnostic",
                    "int32",
                    (SymDim("assembly_diagnostic0"), SymDim("assembly_diagnostic1")),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "assembly_cache_control",
                    "int32",
                    (SymDim("assembly_cache_control0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "assembly_rows",
                    "int32",
                    (SymDim("assembly_rows0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "assembly_unit_start",
                    "int32",
                    (SymDim("assembly_unit_start0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "assembly_unit_size",
                    "int32",
                    (SymDim("assembly_unit_size0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "assembly_metadata",
                    "int32",
                    (SymDim("assembly_metadata0"), SymDim("assembly_metadata1")),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "assembly_coefficients",
                    "float32",
                    (SymDim("assembly_coefficients0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "assembly_inverse",
                    "float32",
                    (SymDim("assembly_inverse0"), SymDim("assembly_inverse1")),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "workspace_exchange",
                    "float32",
                    (SymDim("workspace_exchange0"),),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "soft_result",
                    "float32",
                    (SymDim("soft_result0"), SymDim("soft_result1")),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "assembly_body_basis",
                    "float32",
                    (
                        SymDim("assembly_body_basis0"),
                        SymDim("assembly_body_basis1"),
                        SymDim("assembly_body_basis2"),
                        SymDim("assembly_body_basis3"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                    optional=True,
                    enabled=self.spec.precondition_width == 12,
                ),
                SymbolicTensorSpec(
                    "assembly_body_direction",
                    "float32",
                    (
                        SymDim("assembly_body_direction0"),
                        SymDim("assembly_body_direction1"),
                        SymDim("assembly_body_direction2"),
                    ),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                    optional=True,
                    enabled=self.spec.precondition_width == 12,
                ),
                SymbolicTensorSpec(
                    "hop_index",
                    "int32",
                    (SymDim("hop_index0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "hop_values",
                    "float32",
                    (SymDim("hop_values0"),),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
            ),
            enable_tvm_ffi=False,
        )

    def launch_config(self, blocks: int, cache_blocks: int) -> LaunchConfig:
        assert blocks > 0 and cache_blocks >= 0
        return LaunchConfig(
            grid=(blocks, 1, 1),
            block=(288, 1, 1),
            smem_bytes=512 * 4 + (9 * 4 + 4) * cache_blocks,
        )

    @cute.jit
    def launch(
        self,
        assembly_bounds: CuteTensorLike,
        assembly_rhs: CuteTensorLike,
        history_data: Addressable,
        assembly_solution: Addressable,
        workspace_residual: Addressable,
        workspace_work: CuteTensorLike,
        assembly_diagnostic: Addressable,
        assembly_cache_control: CuteTensorLike,
        assembly_rows: CuteTensorLike,
        assembly_unit_start: CuteTensorLike,
        assembly_unit_size: CuteTensorLike,
        assembly_metadata: CuteTensorLike,
        assembly_coefficients: Addressable,
        assembly_inverse: CuteTensorLike,
        workspace_exchange: CuteTensorLike,
        soft_result: CuteTensorLike,
        assembly_body_basis: CuteTensorLike | None,
        assembly_body_direction: CuteTensorLike | None,
        inner: Int32,
        residual_forwarding: Boolean,
        solver_soft: Int32,
        cache_blocks: Int32,
        hop_index: CuteTensorLike,
        hop_values: CuteTensorLike,
        stream: CuteStreamLike,
    ) -> None:
        blocks = cutlass.Int32(cute.size(assembly_bounds, mode=[0]) - 1)
        dofs = cutlass.Int32(cute.size(assembly_rhs, mode=[0]))
        exchange_count = cutlass.Int32(cute.size(workspace_exchange, mode=[0]))
        coefficient_ptr = assembly_coefficients.iterator
        diagnostic_ptr = assembly_diagnostic.iterator
        history_data = cute.make_tensor(
            history_data.iterator, cute.make_layout((dofs,))
        )
        assembly_solution = cute.make_tensor(
            assembly_solution.iterator, cute.make_layout((dofs,))
        )
        workspace_residual = cute.make_tensor(
            workspace_residual.iterator, cute.make_layout((dofs,))
        )
        assembly_bounds_view: GMemRead[I32] = GMemRead(
            assembly_bounds, alignment_bytes=4
        )
        assembly_rhs_view: GMemRead[F32] = GMemRead(assembly_rhs, alignment_bytes=4)
        history_data_view: GMemReadWrite[F32] = GMemReadWrite(
            history_data, alignment_bytes=4
        )
        assembly_solution_view: GMemReadWrite[F32] = GMemReadWrite(
            assembly_solution, alignment_bytes=4
        )
        workspace_residual_view: GMemReadWrite[F32] = GMemReadWrite(
            workspace_residual, alignment_bytes=4
        )
        workspace_work_view: GMemReadWrite[F32] = GMemReadWrite(
            workspace_work, alignment_bytes=4
        )
        assembly_diagnostic_view: GMemReadWrite[I32] = GMemReadWrite(
            assembly_diagnostic, alignment_bytes=4
        )
        assembly_cache_control_view: GMemRead[I32] = GMemRead(
            assembly_cache_control, alignment_bytes=4
        )
        assembly_rows_view: GMemRead[I32] = GMemRead(assembly_rows, alignment_bytes=4)
        assembly_unit_start_view: GMemRead[I32] = GMemRead(
            assembly_unit_start, alignment_bytes=4
        )
        assembly_unit_size_view: GMemRead[I32] = GMemRead(
            assembly_unit_size, alignment_bytes=4
        )
        assembly_metadata_view: GMemRead[I32] = GMemRead(
            assembly_metadata, alignment_bytes=4
        )
        assembly_coefficients_view: GMemRead[F32] = GMemRead(
            assembly_coefficients, alignment_bytes=4
        )
        assembly_inverse_view: GMemRead[F32] = GMemRead(
            assembly_inverse, alignment_bytes=4
        )
        workspace_exchange_view: GMemReadWrite[F32] = GMemReadWrite(
            workspace_exchange, alignment_bytes=4
        )
        soft_result_view: GMemWrite[F32] = GMemWrite(soft_result, alignment_bytes=4)
        assembly_body_basis_view: GMemRead[F32] | None = None
        if cutlass.const_expr(self.spec.precondition_width == 12):
            assert assembly_body_basis is not None
            assembly_body_basis_view = GMemRead(assembly_body_basis, alignment_bytes=4)
        assembly_body_direction_view: GMemWrite[F32] | None = None
        if cutlass.const_expr(self.spec.precondition_width == 12):
            assert assembly_body_direction is not None
            assembly_body_direction_view = GMemWrite(
                assembly_body_direction, alignment_bytes=4
            )
        hop_index_view: GMemRead[I32] = GMemRead(hop_index, alignment_bytes=4)
        hop_values_view: GMemReadWrite[F32] = GMemReadWrite(
            hop_values, alignment_bytes=4
        )
        record_view: GMemReadWrite[I32] | None = None
        tolerance2 = cutlass.Float32(0)
        a = SparseState(
            self.spec,
            assembly_bounds_view,
            assembly_rhs_view,
            history_data_view,
            assembly_solution_view,
            workspace_residual_view,
            workspace_work_view,
            assembly_diagnostic_view,
            assembly_cache_control_view,
            assembly_rows_view,
            assembly_unit_start_view,
            assembly_unit_size_view,
            assembly_metadata_view,
            assembly_coefficients_view,
            assembly_inverse_view,
            workspace_exchange_view,
            soft_result_view,
            assembly_body_basis_view,
            assembly_body_direction_view,
            hop_index_view,
            hop_values_view,
            record_view,
            inner,
            residual_forwarding,
            solver_soft,
            cache_blocks,
            tolerance2,
            blocks,
            dofs,
            exchange_count,
            coefficient_ptr,
            diagnostic_ptr,
        )
        occupancy = 2 if self.spec.factor_slots == 12 else 0
        self.kernel(a).launch(
            grid=(blocks, 1, 1),
            block=(288, 1, 1),
            smem=512 * 4 + (9 * 4 + 4) * cache_blocks,
            cooperative=True,
            min_blocks_per_mp=occupancy,
            preferred_smem_carveout=100 if occupancy else None,
            stream=stream,
        )

    @cute.kernel
    def kernel(self, a: SparseState) -> None:
        solve_cooperative(
            a,
            self.spec.precondition_width,
            self.spec.factor_slots,
            self.spec.factor_width,
            False,
            True,
        )


@aot_kernel("solver_pcg_adaptive_hop")
@variants(
    MultihopSpec(6, 0, 7),
    MultihopSpec(6, 0, 10),
    MultihopSpec(6, 24, 7),
    MultihopSpec(6, 24, 10),
    MultihopSpec(12, 0, 7),
    MultihopSpec(12, 0, 10),
    MultihopSpec(12, 24, 7),
    MultihopSpec(12, 24, 10),
    MultihopSpec(6, 12, 7),
)
class AdaptiveHopKernel(CuteKernel[MultihopSpec]):
    @classmethod
    def default_spec(cls) -> MultihopSpec:
        return MultihopSpec(6, 0, 7)

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="solver_pcg_adaptive_hop",
            tensors=(
                SymbolicTensorSpec(
                    "assembly_bounds",
                    "int32",
                    (SymDim("assembly_bounds0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "assembly_rhs",
                    "float32",
                    (SymDim("assembly_rhs0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "history_data",
                    "float32",
                    (
                        SymDim("history_data0"),
                        SymDim("history_data1"),
                        SymDim("history_data2"),
                    ),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "assembly_solution",
                    "float32",
                    (
                        SymDim("assembly_solution0"),
                        SymDim("assembly_solution1"),
                        SymDim("assembly_solution2"),
                    ),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "workspace_residual",
                    "float32",
                    (
                        SymDim("workspace_residual0"),
                        SymDim("workspace_residual1"),
                        SymDim("workspace_residual2"),
                    ),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "workspace_work",
                    "float32",
                    (
                        SymDim("workspace_work0"),
                        SymDim("workspace_work1"),
                        SymDim("workspace_work2"),
                    ),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "assembly_diagnostic",
                    "int32",
                    (SymDim("assembly_diagnostic0"), SymDim("assembly_diagnostic1")),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "assembly_cache_control",
                    "int32",
                    (SymDim("assembly_cache_control0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "assembly_rows",
                    "int32",
                    (SymDim("assembly_rows0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "assembly_unit_start",
                    "int32",
                    (SymDim("assembly_unit_start0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "assembly_unit_size",
                    "int32",
                    (SymDim("assembly_unit_size0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "assembly_metadata",
                    "int32",
                    (SymDim("assembly_metadata0"), SymDim("assembly_metadata1")),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "assembly_coefficients",
                    "float32",
                    (SymDim("assembly_coefficients0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "assembly_inverse",
                    "float32",
                    (SymDim("assembly_inverse0"), SymDim("assembly_inverse1")),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "workspace_exchange",
                    "float32",
                    (SymDim("workspace_exchange0"),),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "soft_result",
                    "float32",
                    (SymDim("soft_result0"), SymDim("soft_result1")),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "assembly_body_basis",
                    "float32",
                    (
                        SymDim("assembly_body_basis0"),
                        SymDim("assembly_body_basis1"),
                        SymDim("assembly_body_basis2"),
                        SymDim("assembly_body_basis3"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                    optional=True,
                    enabled=self.spec.precondition_width == 12,
                ),
                SymbolicTensorSpec(
                    "assembly_body_direction",
                    "float32",
                    (
                        SymDim("assembly_body_direction0"),
                        SymDim("assembly_body_direction1"),
                        SymDim("assembly_body_direction2"),
                    ),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                    optional=True,
                    enabled=self.spec.precondition_width == 12,
                ),
                SymbolicTensorSpec(
                    "hop_index",
                    "int32",
                    (SymDim("hop_index0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "hop_values",
                    "float32",
                    (SymDim("hop_values0"),),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "record",
                    "int32",
                    (SymDim("record0"),),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
            ),
            enable_tvm_ffi=False,
        )

    def launch_config(self, blocks: int, cache_blocks: int) -> LaunchConfig:
        assert blocks > 0 and cache_blocks >= 0
        return LaunchConfig(
            grid=(blocks, 1, 1),
            block=(288, 1, 1),
            smem_bytes=512 * 4 + (9 * 4 + 4) * cache_blocks,
        )

    @cute.jit
    def launch(
        self,
        assembly_bounds: CuteTensorLike,
        assembly_rhs: CuteTensorLike,
        history_data: Addressable,
        assembly_solution: Addressable,
        workspace_residual: Addressable,
        workspace_work: CuteTensorLike,
        assembly_diagnostic: Addressable,
        assembly_cache_control: CuteTensorLike,
        assembly_rows: CuteTensorLike,
        assembly_unit_start: CuteTensorLike,
        assembly_unit_size: CuteTensorLike,
        assembly_metadata: CuteTensorLike,
        assembly_coefficients: Addressable,
        assembly_inverse: CuteTensorLike,
        workspace_exchange: CuteTensorLike,
        soft_result: CuteTensorLike,
        assembly_body_basis: CuteTensorLike | None,
        assembly_body_direction: CuteTensorLike | None,
        inner: Int32,
        residual_forwarding: Boolean,
        solver_soft: Int32,
        cache_blocks: Int32,
        hop_index: CuteTensorLike,
        hop_values: CuteTensorLike,
        record: CuteTensorLike,
        tolerance2: Float32,
        stream: CuteStreamLike,
    ) -> None:
        blocks = cutlass.Int32(cute.size(assembly_bounds, mode=[0]) - 1)
        dofs = cutlass.Int32(cute.size(assembly_rhs, mode=[0]))
        exchange_count = cutlass.Int32(cute.size(workspace_exchange, mode=[0]))
        coefficient_ptr = assembly_coefficients.iterator
        diagnostic_ptr = assembly_diagnostic.iterator
        history_data = cute.make_tensor(
            history_data.iterator, cute.make_layout((dofs,))
        )
        assembly_solution = cute.make_tensor(
            assembly_solution.iterator, cute.make_layout((dofs,))
        )
        workspace_residual = cute.make_tensor(
            workspace_residual.iterator, cute.make_layout((dofs,))
        )
        assembly_bounds_view: GMemRead[I32] = GMemRead(
            assembly_bounds, alignment_bytes=4
        )
        assembly_rhs_view: GMemRead[F32] = GMemRead(assembly_rhs, alignment_bytes=4)
        history_data_view: GMemReadWrite[F32] = GMemReadWrite(
            history_data, alignment_bytes=4
        )
        assembly_solution_view: GMemReadWrite[F32] = GMemReadWrite(
            assembly_solution, alignment_bytes=4
        )
        workspace_residual_view: GMemReadWrite[F32] = GMemReadWrite(
            workspace_residual, alignment_bytes=4
        )
        workspace_work_view: GMemReadWrite[F32] = GMemReadWrite(
            workspace_work, alignment_bytes=4
        )
        assembly_diagnostic_view: GMemReadWrite[I32] = GMemReadWrite(
            assembly_diagnostic, alignment_bytes=4
        )
        assembly_cache_control_view: GMemRead[I32] = GMemRead(
            assembly_cache_control, alignment_bytes=4
        )
        assembly_rows_view: GMemRead[I32] = GMemRead(assembly_rows, alignment_bytes=4)
        assembly_unit_start_view: GMemRead[I32] = GMemRead(
            assembly_unit_start, alignment_bytes=4
        )
        assembly_unit_size_view: GMemRead[I32] = GMemRead(
            assembly_unit_size, alignment_bytes=4
        )
        assembly_metadata_view: GMemRead[I32] = GMemRead(
            assembly_metadata, alignment_bytes=4
        )
        assembly_coefficients_view: GMemRead[F32] = GMemRead(
            assembly_coefficients, alignment_bytes=4
        )
        assembly_inverse_view: GMemRead[F32] = GMemRead(
            assembly_inverse, alignment_bytes=4
        )
        workspace_exchange_view: GMemReadWrite[F32] = GMemReadWrite(
            workspace_exchange, alignment_bytes=4
        )
        soft_result_view: GMemWrite[F32] = GMemWrite(soft_result, alignment_bytes=4)
        assembly_body_basis_view: GMemRead[F32] | None = None
        if cutlass.const_expr(self.spec.precondition_width == 12):
            assert assembly_body_basis is not None
            assembly_body_basis_view = GMemRead(assembly_body_basis, alignment_bytes=4)
        assembly_body_direction_view: GMemWrite[F32] | None = None
        if cutlass.const_expr(self.spec.precondition_width == 12):
            assert assembly_body_direction is not None
            assembly_body_direction_view = GMemWrite(
                assembly_body_direction, alignment_bytes=4
            )
        hop_index_view: GMemRead[I32] = GMemRead(hop_index, alignment_bytes=4)
        hop_values_view: GMemReadWrite[F32] = GMemReadWrite(
            hop_values, alignment_bytes=4
        )
        record_view: GMemReadWrite[I32] = GMemReadWrite(record, alignment_bytes=4)
        a = SparseState(
            self.spec,
            assembly_bounds_view,
            assembly_rhs_view,
            history_data_view,
            assembly_solution_view,
            workspace_residual_view,
            workspace_work_view,
            assembly_diagnostic_view,
            assembly_cache_control_view,
            assembly_rows_view,
            assembly_unit_start_view,
            assembly_unit_size_view,
            assembly_metadata_view,
            assembly_coefficients_view,
            assembly_inverse_view,
            workspace_exchange_view,
            soft_result_view,
            assembly_body_basis_view,
            assembly_body_direction_view,
            hop_index_view,
            hop_values_view,
            record_view,
            inner,
            residual_forwarding,
            solver_soft,
            cache_blocks,
            tolerance2,
            blocks,
            dofs,
            exchange_count,
            coefficient_ptr,
            diagnostic_ptr,
        )
        occupancy = 2 if self.spec.factor_slots == 12 else 0
        self.kernel(a).launch(
            grid=(blocks, 1, 1),
            block=(288, 1, 1),
            smem=512 * 4 + (9 * 4 + 4) * cache_blocks,
            cooperative=True,
            min_blocks_per_mp=occupancy,
            preferred_smem_carveout=100 if occupancy else None,
            stream=stream,
        )

    @cute.kernel
    def kernel(self, a: SparseState) -> None:
        solve_cooperative(
            a,
            self.spec.precondition_width,
            self.spec.factor_slots,
            self.spec.factor_width,
            True,
            True,
        )


@aot_kernel("solver_pcg_adaptive_large")
@variants(PcgSpec(6), PcgSpec(12))
class AdaptiveLargeKernel(CuteKernel[PcgSpec]):
    @classmethod
    def default_spec(cls) -> PcgSpec:
        return PcgSpec(6)

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="solver_pcg_adaptive_large",
            tensors=(
                SymbolicTensorSpec(
                    "assembly_bounds",
                    "int32",
                    (SymDim("assembly_bounds0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "assembly_rhs",
                    "float32",
                    (SymDim("assembly_rhs0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "history_data",
                    "float32",
                    (
                        SymDim("history_data0"),
                        SymDim("history_data1"),
                        SymDim("history_data2"),
                    ),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "assembly_solution",
                    "float32",
                    (
                        SymDim("assembly_solution0"),
                        SymDim("assembly_solution1"),
                        SymDim("assembly_solution2"),
                    ),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "workspace_residual",
                    "float32",
                    (
                        SymDim("workspace_residual0"),
                        SymDim("workspace_residual1"),
                        SymDim("workspace_residual2"),
                    ),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "workspace_work",
                    "float32",
                    (
                        SymDim("workspace_work0"),
                        SymDim("workspace_work1"),
                        SymDim("workspace_work2"),
                    ),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "assembly_diagnostic",
                    "int32",
                    (SymDim("assembly_diagnostic0"), SymDim("assembly_diagnostic1")),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "assembly_cache_control",
                    "int32",
                    (SymDim("assembly_cache_control0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "assembly_rows",
                    "int32",
                    (SymDim("assembly_rows0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "assembly_unit_start",
                    "int32",
                    (SymDim("assembly_unit_start0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "assembly_unit_size",
                    "int32",
                    (SymDim("assembly_unit_size0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "assembly_metadata",
                    "int32",
                    (SymDim("assembly_metadata0"), SymDim("assembly_metadata1")),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "assembly_coefficients",
                    "float32",
                    (SymDim("assembly_coefficients0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "assembly_inverse",
                    "float32",
                    (SymDim("assembly_inverse0"), SymDim("assembly_inverse1")),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "workspace_exchange",
                    "float32",
                    (SymDim("workspace_exchange0"),),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "soft_result",
                    "float32",
                    (SymDim("soft_result0"), SymDim("soft_result1")),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "assembly_body_basis",
                    "float32",
                    (
                        SymDim("assembly_body_basis0"),
                        SymDim("assembly_body_basis1"),
                        SymDim("assembly_body_basis2"),
                        SymDim("assembly_body_basis3"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                    optional=True,
                    enabled=self.spec.precondition_width == 12,
                ),
                SymbolicTensorSpec(
                    "assembly_body_direction",
                    "float32",
                    (
                        SymDim("assembly_body_direction0"),
                        SymDim("assembly_body_direction1"),
                        SymDim("assembly_body_direction2"),
                    ),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                    optional=True,
                    enabled=self.spec.precondition_width == 12,
                ),
                SymbolicTensorSpec(
                    "record",
                    "int32",
                    (SymDim("record0"),),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
            ),
            enable_tvm_ffi=False,
        )

    def launch_config(self, blocks: int, cache_blocks: int) -> LaunchConfig:
        assert blocks > 0 and cache_blocks >= 0
        return LaunchConfig(
            grid=(blocks, 1, 1),
            block=(288, 1, 1),
            smem_bytes=512 * 4 + (9 * 4 + 4) * cache_blocks,
        )

    @cute.jit
    def launch(
        self,
        assembly_bounds: CuteTensorLike,
        assembly_rhs: CuteTensorLike,
        history_data: Addressable,
        assembly_solution: Addressable,
        workspace_residual: Addressable,
        workspace_work: CuteTensorLike,
        assembly_diagnostic: Addressable,
        assembly_cache_control: CuteTensorLike,
        assembly_rows: CuteTensorLike,
        assembly_unit_start: CuteTensorLike,
        assembly_unit_size: CuteTensorLike,
        assembly_metadata: CuteTensorLike,
        assembly_coefficients: Addressable,
        assembly_inverse: CuteTensorLike,
        workspace_exchange: CuteTensorLike,
        soft_result: CuteTensorLike,
        assembly_body_basis: CuteTensorLike | None,
        assembly_body_direction: CuteTensorLike | None,
        inner: Int32,
        residual_forwarding: Boolean,
        solver_soft: Int32,
        cache_blocks: Int32,
        record: CuteTensorLike,
        tolerance2: Float32,
        stream: CuteStreamLike,
    ) -> None:
        blocks = cutlass.Int32(cute.size(assembly_bounds, mode=[0]) - 1)
        dofs = cutlass.Int32(cute.size(assembly_rhs, mode=[0]))
        exchange_count = cutlass.Int32(cute.size(workspace_exchange, mode=[0]))
        coefficient_ptr = assembly_coefficients.iterator
        diagnostic_ptr = assembly_diagnostic.iterator
        history_data = cute.make_tensor(
            history_data.iterator, cute.make_layout((dofs,))
        )
        assembly_solution = cute.make_tensor(
            assembly_solution.iterator, cute.make_layout((dofs,))
        )
        workspace_residual = cute.make_tensor(
            workspace_residual.iterator, cute.make_layout((dofs,))
        )
        assembly_bounds_view: GMemRead[I32] = GMemRead(
            assembly_bounds, alignment_bytes=4
        )
        assembly_rhs_view: GMemRead[F32] = GMemRead(assembly_rhs, alignment_bytes=4)
        history_data_view: GMemReadWrite[F32] = GMemReadWrite(
            history_data, alignment_bytes=4
        )
        assembly_solution_view: GMemReadWrite[F32] = GMemReadWrite(
            assembly_solution, alignment_bytes=4
        )
        workspace_residual_view: GMemReadWrite[F32] = GMemReadWrite(
            workspace_residual, alignment_bytes=4
        )
        workspace_work_view: GMemReadWrite[F32] = GMemReadWrite(
            workspace_work, alignment_bytes=4
        )
        assembly_diagnostic_view: GMemReadWrite[I32] = GMemReadWrite(
            assembly_diagnostic, alignment_bytes=4
        )
        assembly_cache_control_view: GMemRead[I32] = GMemRead(
            assembly_cache_control, alignment_bytes=4
        )
        assembly_rows_view: GMemRead[I32] = GMemRead(assembly_rows, alignment_bytes=4)
        assembly_unit_start_view: GMemRead[I32] = GMemRead(
            assembly_unit_start, alignment_bytes=4
        )
        assembly_unit_size_view: GMemRead[I32] = GMemRead(
            assembly_unit_size, alignment_bytes=4
        )
        assembly_metadata_view: GMemRead[I32] = GMemRead(
            assembly_metadata, alignment_bytes=4
        )
        assembly_coefficients_view: GMemRead[F32] = GMemRead(
            assembly_coefficients, alignment_bytes=4
        )
        assembly_inverse_view: GMemRead[F32] = GMemRead(
            assembly_inverse, alignment_bytes=4
        )
        workspace_exchange_view: GMemReadWrite[F32] = GMemReadWrite(
            workspace_exchange, alignment_bytes=4
        )
        soft_result_view: GMemWrite[F32] = GMemWrite(soft_result, alignment_bytes=4)
        assembly_body_basis_view: GMemRead[F32] | None = None
        if cutlass.const_expr(self.spec.precondition_width == 12):
            assert assembly_body_basis is not None
            assembly_body_basis_view = GMemRead(assembly_body_basis, alignment_bytes=4)
        assembly_body_direction_view: GMemWrite[F32] | None = None
        if cutlass.const_expr(self.spec.precondition_width == 12):
            assert assembly_body_direction is not None
            assembly_body_direction_view = GMemWrite(
                assembly_body_direction, alignment_bytes=4
            )
        record_view: GMemReadWrite[I32] = GMemReadWrite(record, alignment_bytes=4)
        hop_index_view: GMemRead[I32] | None = None
        hop_values_view: GMemReadWrite[F32] | None = None
        a = SparseState(
            self.spec,
            assembly_bounds_view,
            assembly_rhs_view,
            history_data_view,
            assembly_solution_view,
            workspace_residual_view,
            workspace_work_view,
            assembly_diagnostic_view,
            assembly_cache_control_view,
            assembly_rows_view,
            assembly_unit_start_view,
            assembly_unit_size_view,
            assembly_metadata_view,
            assembly_coefficients_view,
            assembly_inverse_view,
            workspace_exchange_view,
            soft_result_view,
            assembly_body_basis_view,
            assembly_body_direction_view,
            hop_index_view,
            hop_values_view,
            record_view,
            inner,
            residual_forwarding,
            solver_soft,
            cache_blocks,
            tolerance2,
            blocks,
            dofs,
            exchange_count,
            coefficient_ptr,
            diagnostic_ptr,
        )
        occupancy = 3
        self.kernel(a).launch(
            grid=(blocks, 1, 1),
            block=(288, 1, 1),
            smem=512 * 4 + (9 * 4 + 4) * cache_blocks,
            cooperative=True,
            min_blocks_per_mp=occupancy,
            preferred_smem_carveout=100 if occupancy else None,
            stream=stream,
        )

    @cute.kernel
    def kernel(self, a: SparseState) -> None:
        solve_cooperative(a, self.spec.precondition_width, 0, 0, True, False)


@aot_kernel("solver_pcg_adaptive_hop_large")
@variants(
    AdaptiveHopLargeSpec(6, 0, 7),
    AdaptiveHopLargeSpec(6, 0, 10),
    AdaptiveHopLargeSpec(12, 0, 7),
    AdaptiveHopLargeSpec(12, 0, 10),
)
class AdaptiveHopLargeKernel(CuteKernel[AdaptiveHopLargeSpec]):
    @classmethod
    def default_spec(cls) -> AdaptiveHopLargeSpec:
        return AdaptiveHopLargeSpec(6, 0, 7)

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="solver_pcg_adaptive_hop_large",
            tensors=(
                SymbolicTensorSpec(
                    "assembly_bounds",
                    "int32",
                    (SymDim("assembly_bounds0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "assembly_rhs",
                    "float32",
                    (SymDim("assembly_rhs0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "history_data",
                    "float32",
                    (
                        SymDim("history_data0"),
                        SymDim("history_data1"),
                        SymDim("history_data2"),
                    ),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "assembly_solution",
                    "float32",
                    (
                        SymDim("assembly_solution0"),
                        SymDim("assembly_solution1"),
                        SymDim("assembly_solution2"),
                    ),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "workspace_residual",
                    "float32",
                    (
                        SymDim("workspace_residual0"),
                        SymDim("workspace_residual1"),
                        SymDim("workspace_residual2"),
                    ),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "workspace_work",
                    "float32",
                    (
                        SymDim("workspace_work0"),
                        SymDim("workspace_work1"),
                        SymDim("workspace_work2"),
                    ),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "assembly_diagnostic",
                    "int32",
                    (SymDim("assembly_diagnostic0"), SymDim("assembly_diagnostic1")),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "assembly_cache_control",
                    "int32",
                    (SymDim("assembly_cache_control0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "assembly_rows",
                    "int32",
                    (SymDim("assembly_rows0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "assembly_unit_start",
                    "int32",
                    (SymDim("assembly_unit_start0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "assembly_unit_size",
                    "int32",
                    (SymDim("assembly_unit_size0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "assembly_metadata",
                    "int32",
                    (SymDim("assembly_metadata0"), SymDim("assembly_metadata1")),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "assembly_coefficients",
                    "float32",
                    (SymDim("assembly_coefficients0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "assembly_inverse",
                    "float32",
                    (SymDim("assembly_inverse0"), SymDim("assembly_inverse1")),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "workspace_exchange",
                    "float32",
                    (SymDim("workspace_exchange0"),),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "soft_result",
                    "float32",
                    (SymDim("soft_result0"), SymDim("soft_result1")),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "assembly_body_basis",
                    "float32",
                    (
                        SymDim("assembly_body_basis0"),
                        SymDim("assembly_body_basis1"),
                        SymDim("assembly_body_basis2"),
                        SymDim("assembly_body_basis3"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                    optional=True,
                    enabled=self.spec.precondition_width == 12,
                ),
                SymbolicTensorSpec(
                    "assembly_body_direction",
                    "float32",
                    (
                        SymDim("assembly_body_direction0"),
                        SymDim("assembly_body_direction1"),
                        SymDim("assembly_body_direction2"),
                    ),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                    optional=True,
                    enabled=self.spec.precondition_width == 12,
                ),
                SymbolicTensorSpec(
                    "hop_index",
                    "int32",
                    (SymDim("hop_index0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "hop_values",
                    "float32",
                    (SymDim("hop_values0"),),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "record",
                    "int32",
                    (SymDim("record0"),),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
            ),
            enable_tvm_ffi=False,
        )

    def launch_config(self, blocks: int, cache_blocks: int) -> LaunchConfig:
        assert blocks > 0 and cache_blocks >= 0
        return LaunchConfig(
            grid=(blocks, 1, 1),
            block=(288, 1, 1),
            smem_bytes=512 * 4 + (9 * 4 + 4) * cache_blocks,
        )

    @cute.jit
    def launch(
        self,
        assembly_bounds: CuteTensorLike,
        assembly_rhs: CuteTensorLike,
        history_data: Addressable,
        assembly_solution: Addressable,
        workspace_residual: Addressable,
        workspace_work: CuteTensorLike,
        assembly_diagnostic: Addressable,
        assembly_cache_control: CuteTensorLike,
        assembly_rows: CuteTensorLike,
        assembly_unit_start: CuteTensorLike,
        assembly_unit_size: CuteTensorLike,
        assembly_metadata: CuteTensorLike,
        assembly_coefficients: Addressable,
        assembly_inverse: CuteTensorLike,
        workspace_exchange: CuteTensorLike,
        soft_result: CuteTensorLike,
        assembly_body_basis: CuteTensorLike | None,
        assembly_body_direction: CuteTensorLike | None,
        inner: Int32,
        residual_forwarding: Boolean,
        solver_soft: Int32,
        cache_blocks: Int32,
        hop_index: CuteTensorLike,
        hop_values: CuteTensorLike,
        record: CuteTensorLike,
        tolerance2: Float32,
        stream: CuteStreamLike,
    ) -> None:
        blocks = cutlass.Int32(cute.size(assembly_bounds, mode=[0]) - 1)
        dofs = cutlass.Int32(cute.size(assembly_rhs, mode=[0]))
        exchange_count = cutlass.Int32(cute.size(workspace_exchange, mode=[0]))
        coefficient_ptr = assembly_coefficients.iterator
        diagnostic_ptr = assembly_diagnostic.iterator
        history_data = cute.make_tensor(
            history_data.iterator, cute.make_layout((dofs,))
        )
        assembly_solution = cute.make_tensor(
            assembly_solution.iterator, cute.make_layout((dofs,))
        )
        workspace_residual = cute.make_tensor(
            workspace_residual.iterator, cute.make_layout((dofs,))
        )
        assembly_bounds_view: GMemRead[I32] = GMemRead(
            assembly_bounds, alignment_bytes=4
        )
        assembly_rhs_view: GMemRead[F32] = GMemRead(assembly_rhs, alignment_bytes=4)
        history_data_view: GMemReadWrite[F32] = GMemReadWrite(
            history_data, alignment_bytes=4
        )
        assembly_solution_view: GMemReadWrite[F32] = GMemReadWrite(
            assembly_solution, alignment_bytes=4
        )
        workspace_residual_view: GMemReadWrite[F32] = GMemReadWrite(
            workspace_residual, alignment_bytes=4
        )
        workspace_work_view: GMemReadWrite[F32] = GMemReadWrite(
            workspace_work, alignment_bytes=4
        )
        assembly_diagnostic_view: GMemReadWrite[I32] = GMemReadWrite(
            assembly_diagnostic, alignment_bytes=4
        )
        assembly_cache_control_view: GMemRead[I32] = GMemRead(
            assembly_cache_control, alignment_bytes=4
        )
        assembly_rows_view: GMemRead[I32] = GMemRead(assembly_rows, alignment_bytes=4)
        assembly_unit_start_view: GMemRead[I32] = GMemRead(
            assembly_unit_start, alignment_bytes=4
        )
        assembly_unit_size_view: GMemRead[I32] = GMemRead(
            assembly_unit_size, alignment_bytes=4
        )
        assembly_metadata_view: GMemRead[I32] = GMemRead(
            assembly_metadata, alignment_bytes=4
        )
        assembly_coefficients_view: GMemRead[F32] = GMemRead(
            assembly_coefficients, alignment_bytes=4
        )
        assembly_inverse_view: GMemRead[F32] = GMemRead(
            assembly_inverse, alignment_bytes=4
        )
        workspace_exchange_view: GMemReadWrite[F32] = GMemReadWrite(
            workspace_exchange, alignment_bytes=4
        )
        soft_result_view: GMemWrite[F32] = GMemWrite(soft_result, alignment_bytes=4)
        assembly_body_basis_view: GMemRead[F32] | None = None
        if cutlass.const_expr(self.spec.precondition_width == 12):
            assert assembly_body_basis is not None
            assembly_body_basis_view = GMemRead(assembly_body_basis, alignment_bytes=4)
        assembly_body_direction_view: GMemWrite[F32] | None = None
        if cutlass.const_expr(self.spec.precondition_width == 12):
            assert assembly_body_direction is not None
            assembly_body_direction_view = GMemWrite(
                assembly_body_direction, alignment_bytes=4
            )
        hop_index_view: GMemRead[I32] = GMemRead(hop_index, alignment_bytes=4)
        hop_values_view: GMemReadWrite[F32] = GMemReadWrite(
            hop_values, alignment_bytes=4
        )
        record_view: GMemReadWrite[I32] = GMemReadWrite(record, alignment_bytes=4)
        a = SparseState(
            self.spec,
            assembly_bounds_view,
            assembly_rhs_view,
            history_data_view,
            assembly_solution_view,
            workspace_residual_view,
            workspace_work_view,
            assembly_diagnostic_view,
            assembly_cache_control_view,
            assembly_rows_view,
            assembly_unit_start_view,
            assembly_unit_size_view,
            assembly_metadata_view,
            assembly_coefficients_view,
            assembly_inverse_view,
            workspace_exchange_view,
            soft_result_view,
            assembly_body_basis_view,
            assembly_body_direction_view,
            hop_index_view,
            hop_values_view,
            record_view,
            inner,
            residual_forwarding,
            solver_soft,
            cache_blocks,
            tolerance2,
            blocks,
            dofs,
            exchange_count,
            coefficient_ptr,
            diagnostic_ptr,
        )
        occupancy = 3
        self.kernel(a).launch(
            grid=(blocks, 1, 1),
            block=(288, 1, 1),
            smem=512 * 4 + (9 * 4 + 4) * cache_blocks,
            cooperative=True,
            min_blocks_per_mp=occupancy,
            preferred_smem_carveout=100 if occupancy else None,
            stream=stream,
        )

    @cute.kernel
    def kernel(self, a: SparseState) -> None:
        solve_cooperative(
            a,
            self.spec.precondition_width,
            self.spec.factor_slots,
            self.spec.factor_width,
            True,
            True,
        )


@aot_kernel("solver_pcg_packed")
@variants(PackedSpec(6, 2), PackedSpec(6, 3), PackedSpec(12, 2), PackedSpec(12, 3))
class PackedKernel(CuteKernel[PackedSpec]):
    @classmethod
    def default_spec(cls) -> PackedSpec:
        return PackedSpec(6, 2)

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="solver_pcg_packed",
            tensors=(
                SymbolicTensorSpec(
                    "assembly_bounds",
                    "int32",
                    (SymDim("assembly_bounds0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "assembly_rhs",
                    "float32",
                    (SymDim("assembly_rhs0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "history_data",
                    "float32",
                    (
                        SymDim("history_data0"),
                        SymDim("history_data1"),
                        SymDim("history_data2"),
                    ),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "assembly_solution",
                    "float32",
                    (
                        SymDim("assembly_solution0"),
                        SymDim("assembly_solution1"),
                        SymDim("assembly_solution2"),
                    ),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "workspace_residual",
                    "float32",
                    (
                        SymDim("workspace_residual0"),
                        SymDim("workspace_residual1"),
                        SymDim("workspace_residual2"),
                    ),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "workspace_work",
                    "float32",
                    (
                        SymDim("workspace_work0"),
                        SymDim("workspace_work1"),
                        SymDim("workspace_work2"),
                    ),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "assembly_diagnostic",
                    "int32",
                    (SymDim("assembly_diagnostic0"), SymDim("assembly_diagnostic1")),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "assembly_cache_control",
                    "int32",
                    (SymDim("assembly_cache_control0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "assembly_rows",
                    "int32",
                    (SymDim("assembly_rows0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "assembly_unit_start",
                    "int32",
                    (SymDim("assembly_unit_start0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "assembly_unit_size",
                    "int32",
                    (SymDim("assembly_unit_size0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "assembly_metadata",
                    "int32",
                    (SymDim("assembly_metadata0"), SymDim("assembly_metadata1")),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "assembly_coefficients",
                    "float32",
                    (SymDim("assembly_coefficients0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "assembly_inverse",
                    "float32",
                    (SymDim("assembly_inverse0"), SymDim("assembly_inverse1")),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "workspace_exchange",
                    "float32",
                    (SymDim("workspace_exchange0"),),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "soft_result",
                    "float32",
                    (SymDim("soft_result0"), SymDim("soft_result1")),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "assembly_body_basis",
                    "float32",
                    (
                        SymDim("assembly_body_basis0"),
                        SymDim("assembly_body_basis1"),
                        SymDim("assembly_body_basis2"),
                        SymDim("assembly_body_basis3"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                    optional=True,
                    enabled=self.spec.precondition_width == 12,
                ),
                SymbolicTensorSpec(
                    "assembly_body_direction",
                    "float32",
                    (
                        SymDim("assembly_body_direction0"),
                        SymDim("assembly_body_direction1"),
                        SymDim("assembly_body_direction2"),
                    ),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                    optional=True,
                    enabled=self.spec.precondition_width == 12,
                ),
            ),
            enable_tvm_ffi=False,
        )

    def launch_config(self, blocks: int, cache_blocks: int) -> LaunchConfig:
        assert blocks > 0 and cache_blocks >= 0
        return LaunchConfig(
            grid=(1, 1, 1),
            block=(PARTITION_THREADS * self.spec.tiles, 1, 1),
            smem_bytes=self.spec.tiles * (PACKED_WORDS * 4 + 40 * cache_blocks),
        )

    @cute.jit
    def launch(
        self,
        assembly_bounds: CuteTensorLike,
        assembly_rhs: CuteTensorLike,
        history_data: Addressable,
        assembly_solution: Addressable,
        workspace_residual: Addressable,
        workspace_work: CuteTensorLike,
        assembly_diagnostic: Addressable,
        assembly_cache_control: CuteTensorLike,
        assembly_rows: CuteTensorLike,
        assembly_unit_start: CuteTensorLike,
        assembly_unit_size: CuteTensorLike,
        assembly_metadata: CuteTensorLike,
        assembly_coefficients: Addressable,
        assembly_inverse: CuteTensorLike,
        workspace_exchange: CuteTensorLike,
        soft_result: CuteTensorLike,
        assembly_body_basis: CuteTensorLike | None,
        assembly_body_direction: CuteTensorLike | None,
        inner: Int32,
        residual_forwarding: Boolean,
        solver_soft: Int32,
        cache_blocks: Int32,
        stream: CuteStreamLike,
    ) -> None:
        blocks = cutlass.Int32(cute.size(assembly_bounds, mode=[0]) - 1)
        dofs = cutlass.Int32(cute.size(assembly_rhs, mode=[0]))
        exchange_count = cutlass.Int32(cute.size(workspace_exchange, mode=[0]))
        coefficient_ptr = assembly_coefficients.iterator
        diagnostic_ptr = assembly_diagnostic.iterator
        history_data = cute.make_tensor(
            history_data.iterator, cute.make_layout((dofs,))
        )
        assembly_solution = cute.make_tensor(
            assembly_solution.iterator, cute.make_layout((dofs,))
        )
        workspace_residual = cute.make_tensor(
            workspace_residual.iterator, cute.make_layout((dofs,))
        )
        assembly_bounds_view: GMemRead[I32] = GMemRead(
            assembly_bounds, alignment_bytes=4
        )
        assembly_rhs_view: GMemRead[F32] = GMemRead(assembly_rhs, alignment_bytes=4)
        history_data_view: GMemReadWrite[F32] = GMemReadWrite(
            history_data, alignment_bytes=4
        )
        assembly_solution_view: GMemReadWrite[F32] = GMemReadWrite(
            assembly_solution, alignment_bytes=4
        )
        workspace_residual_view: GMemReadWrite[F32] = GMemReadWrite(
            workspace_residual, alignment_bytes=4
        )
        workspace_work_view: GMemReadWrite[F32] = GMemReadWrite(
            workspace_work, alignment_bytes=4
        )
        assembly_diagnostic_view: GMemReadWrite[I32] = GMemReadWrite(
            assembly_diagnostic, alignment_bytes=4
        )
        assembly_cache_control_view: GMemRead[I32] = GMemRead(
            assembly_cache_control, alignment_bytes=4
        )
        assembly_rows_view: GMemRead[I32] = GMemRead(assembly_rows, alignment_bytes=4)
        assembly_unit_start_view: GMemRead[I32] = GMemRead(
            assembly_unit_start, alignment_bytes=4
        )
        assembly_unit_size_view: GMemRead[I32] = GMemRead(
            assembly_unit_size, alignment_bytes=4
        )
        assembly_metadata_view: GMemRead[I32] = GMemRead(
            assembly_metadata, alignment_bytes=4
        )
        assembly_coefficients_view: GMemRead[F32] = GMemRead(
            assembly_coefficients, alignment_bytes=4
        )
        assembly_inverse_view: GMemRead[F32] = GMemRead(
            assembly_inverse, alignment_bytes=4
        )
        workspace_exchange_view: GMemReadWrite[F32] = GMemReadWrite(
            workspace_exchange, alignment_bytes=4
        )
        soft_result_view: GMemWrite[F32] = GMemWrite(soft_result, alignment_bytes=4)
        assembly_body_basis_view: GMemRead[F32] | None = None
        if cutlass.const_expr(self.spec.precondition_width == 12):
            assert assembly_body_basis is not None
            assembly_body_basis_view = GMemRead(assembly_body_basis, alignment_bytes=4)
        assembly_body_direction_view: GMemWrite[F32] | None = None
        if cutlass.const_expr(self.spec.precondition_width == 12):
            assert assembly_body_direction is not None
            assembly_body_direction_view = GMemWrite(
                assembly_body_direction, alignment_bytes=4
            )
        hop_index_view: GMemRead[I32] | None = None
        hop_values_view: GMemReadWrite[F32] | None = None
        record_view: GMemReadWrite[I32] | None = None
        tolerance2 = cutlass.Float32(0)
        a = SparseState(
            self.spec,
            assembly_bounds_view,
            assembly_rhs_view,
            history_data_view,
            assembly_solution_view,
            workspace_residual_view,
            workspace_work_view,
            assembly_diagnostic_view,
            assembly_cache_control_view,
            assembly_rows_view,
            assembly_unit_start_view,
            assembly_unit_size_view,
            assembly_metadata_view,
            assembly_coefficients_view,
            assembly_inverse_view,
            workspace_exchange_view,
            soft_result_view,
            assembly_body_basis_view,
            assembly_body_direction_view,
            hop_index_view,
            hop_values_view,
            record_view,
            inner,
            residual_forwarding,
            solver_soft,
            cache_blocks,
            tolerance2,
            blocks,
            dofs,
            exchange_count,
            coefficient_ptr,
            diagnostic_ptr,
        )
        self.kernel(a).launch(
            grid=(1, 1, 1),
            block=(PARTITION_THREADS * self.spec.tiles, 1, 1),
            smem=self.spec.tiles * (PACKED_WORDS * 4 + 40 * cache_blocks),
            min_blocks_per_mp=1,
            stream=stream,
        )

    @cute.kernel
    def kernel(self, a: SparseState) -> None:
        solve_packed(
            a, self.spec.precondition_width, 0, 0, False, False, self.spec.tiles
        )


@aot_kernel("solver_pcg_adaptive_packed")
@variants(PackedSpec(6, 2), PackedSpec(6, 3), PackedSpec(12, 2), PackedSpec(12, 3))
class AdaptivePackedKernel(CuteKernel[PackedSpec]):
    @classmethod
    def default_spec(cls) -> PackedSpec:
        return PackedSpec(6, 2)

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="solver_pcg_adaptive_packed",
            tensors=(
                SymbolicTensorSpec(
                    "assembly_bounds",
                    "int32",
                    (SymDim("assembly_bounds0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "assembly_rhs",
                    "float32",
                    (SymDim("assembly_rhs0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "history_data",
                    "float32",
                    (
                        SymDim("history_data0"),
                        SymDim("history_data1"),
                        SymDim("history_data2"),
                    ),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "assembly_solution",
                    "float32",
                    (
                        SymDim("assembly_solution0"),
                        SymDim("assembly_solution1"),
                        SymDim("assembly_solution2"),
                    ),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "workspace_residual",
                    "float32",
                    (
                        SymDim("workspace_residual0"),
                        SymDim("workspace_residual1"),
                        SymDim("workspace_residual2"),
                    ),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "workspace_work",
                    "float32",
                    (
                        SymDim("workspace_work0"),
                        SymDim("workspace_work1"),
                        SymDim("workspace_work2"),
                    ),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "assembly_diagnostic",
                    "int32",
                    (SymDim("assembly_diagnostic0"), SymDim("assembly_diagnostic1")),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "assembly_cache_control",
                    "int32",
                    (SymDim("assembly_cache_control0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "assembly_rows",
                    "int32",
                    (SymDim("assembly_rows0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "assembly_unit_start",
                    "int32",
                    (SymDim("assembly_unit_start0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "assembly_unit_size",
                    "int32",
                    (SymDim("assembly_unit_size0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "assembly_metadata",
                    "int32",
                    (SymDim("assembly_metadata0"), SymDim("assembly_metadata1")),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "assembly_coefficients",
                    "float32",
                    (SymDim("assembly_coefficients0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "assembly_inverse",
                    "float32",
                    (SymDim("assembly_inverse0"), SymDim("assembly_inverse1")),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "workspace_exchange",
                    "float32",
                    (SymDim("workspace_exchange0"),),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "soft_result",
                    "float32",
                    (SymDim("soft_result0"), SymDim("soft_result1")),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "assembly_body_basis",
                    "float32",
                    (
                        SymDim("assembly_body_basis0"),
                        SymDim("assembly_body_basis1"),
                        SymDim("assembly_body_basis2"),
                        SymDim("assembly_body_basis3"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                    optional=True,
                    enabled=self.spec.precondition_width == 12,
                ),
                SymbolicTensorSpec(
                    "assembly_body_direction",
                    "float32",
                    (
                        SymDim("assembly_body_direction0"),
                        SymDim("assembly_body_direction1"),
                        SymDim("assembly_body_direction2"),
                    ),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                    optional=True,
                    enabled=self.spec.precondition_width == 12,
                ),
                SymbolicTensorSpec(
                    "record",
                    "int32",
                    (SymDim("record0"),),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
            ),
            enable_tvm_ffi=False,
        )

    def launch_config(self, blocks: int, cache_blocks: int) -> LaunchConfig:
        assert blocks > 0 and cache_blocks >= 0
        return LaunchConfig(
            grid=(1, 1, 1),
            block=(PARTITION_THREADS * self.spec.tiles, 1, 1),
            smem_bytes=self.spec.tiles * (PACKED_WORDS * 4 + 40 * cache_blocks),
        )

    @cute.jit
    def launch(
        self,
        assembly_bounds: CuteTensorLike,
        assembly_rhs: CuteTensorLike,
        history_data: Addressable,
        assembly_solution: Addressable,
        workspace_residual: Addressable,
        workspace_work: CuteTensorLike,
        assembly_diagnostic: Addressable,
        assembly_cache_control: CuteTensorLike,
        assembly_rows: CuteTensorLike,
        assembly_unit_start: CuteTensorLike,
        assembly_unit_size: CuteTensorLike,
        assembly_metadata: CuteTensorLike,
        assembly_coefficients: Addressable,
        assembly_inverse: CuteTensorLike,
        workspace_exchange: CuteTensorLike,
        soft_result: CuteTensorLike,
        assembly_body_basis: CuteTensorLike | None,
        assembly_body_direction: CuteTensorLike | None,
        inner: Int32,
        residual_forwarding: Boolean,
        solver_soft: Int32,
        cache_blocks: Int32,
        record: CuteTensorLike,
        tolerance2: Float32,
        stream: CuteStreamLike,
    ) -> None:
        blocks = cutlass.Int32(cute.size(assembly_bounds, mode=[0]) - 1)
        dofs = cutlass.Int32(cute.size(assembly_rhs, mode=[0]))
        exchange_count = cutlass.Int32(cute.size(workspace_exchange, mode=[0]))
        coefficient_ptr = assembly_coefficients.iterator
        diagnostic_ptr = assembly_diagnostic.iterator
        history_data = cute.make_tensor(
            history_data.iterator, cute.make_layout((dofs,))
        )
        assembly_solution = cute.make_tensor(
            assembly_solution.iterator, cute.make_layout((dofs,))
        )
        workspace_residual = cute.make_tensor(
            workspace_residual.iterator, cute.make_layout((dofs,))
        )
        assembly_bounds_view: GMemRead[I32] = GMemRead(
            assembly_bounds, alignment_bytes=4
        )
        assembly_rhs_view: GMemRead[F32] = GMemRead(assembly_rhs, alignment_bytes=4)
        history_data_view: GMemReadWrite[F32] = GMemReadWrite(
            history_data, alignment_bytes=4
        )
        assembly_solution_view: GMemReadWrite[F32] = GMemReadWrite(
            assembly_solution, alignment_bytes=4
        )
        workspace_residual_view: GMemReadWrite[F32] = GMemReadWrite(
            workspace_residual, alignment_bytes=4
        )
        workspace_work_view: GMemReadWrite[F32] = GMemReadWrite(
            workspace_work, alignment_bytes=4
        )
        assembly_diagnostic_view: GMemReadWrite[I32] = GMemReadWrite(
            assembly_diagnostic, alignment_bytes=4
        )
        assembly_cache_control_view: GMemRead[I32] = GMemRead(
            assembly_cache_control, alignment_bytes=4
        )
        assembly_rows_view: GMemRead[I32] = GMemRead(assembly_rows, alignment_bytes=4)
        assembly_unit_start_view: GMemRead[I32] = GMemRead(
            assembly_unit_start, alignment_bytes=4
        )
        assembly_unit_size_view: GMemRead[I32] = GMemRead(
            assembly_unit_size, alignment_bytes=4
        )
        assembly_metadata_view: GMemRead[I32] = GMemRead(
            assembly_metadata, alignment_bytes=4
        )
        assembly_coefficients_view: GMemRead[F32] = GMemRead(
            assembly_coefficients, alignment_bytes=4
        )
        assembly_inverse_view: GMemRead[F32] = GMemRead(
            assembly_inverse, alignment_bytes=4
        )
        workspace_exchange_view: GMemReadWrite[F32] = GMemReadWrite(
            workspace_exchange, alignment_bytes=4
        )
        soft_result_view: GMemWrite[F32] = GMemWrite(soft_result, alignment_bytes=4)
        assembly_body_basis_view: GMemRead[F32] | None = None
        if cutlass.const_expr(self.spec.precondition_width == 12):
            assert assembly_body_basis is not None
            assembly_body_basis_view = GMemRead(assembly_body_basis, alignment_bytes=4)
        assembly_body_direction_view: GMemWrite[F32] | None = None
        if cutlass.const_expr(self.spec.precondition_width == 12):
            assert assembly_body_direction is not None
            assembly_body_direction_view = GMemWrite(
                assembly_body_direction, alignment_bytes=4
            )
        record_view: GMemReadWrite[I32] = GMemReadWrite(record, alignment_bytes=4)
        hop_index_view: GMemRead[I32] | None = None
        hop_values_view: GMemReadWrite[F32] | None = None
        a = SparseState(
            self.spec,
            assembly_bounds_view,
            assembly_rhs_view,
            history_data_view,
            assembly_solution_view,
            workspace_residual_view,
            workspace_work_view,
            assembly_diagnostic_view,
            assembly_cache_control_view,
            assembly_rows_view,
            assembly_unit_start_view,
            assembly_unit_size_view,
            assembly_metadata_view,
            assembly_coefficients_view,
            assembly_inverse_view,
            workspace_exchange_view,
            soft_result_view,
            assembly_body_basis_view,
            assembly_body_direction_view,
            hop_index_view,
            hop_values_view,
            record_view,
            inner,
            residual_forwarding,
            solver_soft,
            cache_blocks,
            tolerance2,
            blocks,
            dofs,
            exchange_count,
            coefficient_ptr,
            diagnostic_ptr,
        )
        self.kernel(a).launch(
            grid=(1, 1, 1),
            block=(PARTITION_THREADS * self.spec.tiles, 1, 1),
            smem=self.spec.tiles * (PACKED_WORDS * 4 + 40 * cache_blocks),
            min_blocks_per_mp=1,
            stream=stream,
        )

    @cute.kernel
    def kernel(self, a: SparseState) -> None:
        solve_packed(
            a, self.spec.precondition_width, 0, 0, True, False, self.spec.tiles
        )
