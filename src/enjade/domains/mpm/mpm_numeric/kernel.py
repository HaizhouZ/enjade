"""Mixed compact numeric assembly."""

from __future__ import annotations

from cutlass.cute import Int32
from kCuteDSL.aot import AotSpec, SymbolicTensorSpec, SymDim, aot_kernel, variants
from kCuteDSL.core import CuteKernel, GMemRead, GMemReadWrite, GMemWrite, LaunchConfig
from kCuteDSL.dsl import cute, cutlass
from kCuteDSL.types import F32, I32, CuteStreamLike, CuteTensorLike

from enjade.backend.device.components import AtomicFlags
from enjade.backend.device.spec import Addressable
from enjade.core.operators.blocks.common import joint_affine_cross
from enjade.core.operators.blocks.components import MaterialFactors
from enjade.core.operators.blocks.spec import FactorSpec
from enjade.domains.mpm.mpm_numeric.common import numeric_block
from enjade.domains.mpm.mpm_numeric.spec import NumericSpec
from enjade.domains.mpm.mpm_state.common import geometry_row


@aot_kernel("model_mpm_solver_numeric")
@variants(
    NumericSpec(6, False),
    NumericSpec(6, True),
    NumericSpec(12, False),
    NumericSpec(12, True),
)
class NumericKernel(CuteKernel[NumericSpec]):
    @classmethod
    def default_spec(cls) -> NumericSpec:
        return NumericSpec(6, False)

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="numeric",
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
                    "inverse",
                    "float32",
                    (
                        SymDim("inverse0"),
                        SymDim("inverse1"),
                    ),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "rows",
                    "int32",
                    (SymDim("rows0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "metadata",
                    "int32",
                    (
                        SymDim("metadata0"),
                        SymDim("metadata1"),
                    ),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "coefficients",
                    "float32",
                    (SymDim("coefficients0"),),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "rhs",
                    "float32",
                    (SymDim("rhs0"),),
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
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "body_mode",
                    "int32",
                    (SymDim("body_mode0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "body_ranges",
                    "int32",
                    (SymDim("body_ranges0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "body_inverse",
                    "float32",
                    (
                        SymDim("body_inverse0"),
                        SymDim("body_inverse1"),
                        SymDim("body_inverse2"),
                        SymDim("body_inverse3"),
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
                    "read",
                    stride_mode="dynamic_row_major",
                    optional=True,
                    enabled=self.spec.width == 6,
                ),
                SymbolicTensorSpec(
                    "body_partial",
                    "float32",
                    (
                        SymDim("body_partial0"),
                        SymDim("body_partial1"),
                        SymDim("body_partial2"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                    optional=True,
                    enabled=self.spec.width == 6,
                ),
                SymbolicTensorSpec(
                    "body_diagonal",
                    "float32",
                    (
                        SymDim("body_diagonal0"),
                        SymDim("body_diagonal1"),
                        SymDim("body_diagonal2"),
                        SymDim("body_diagonal3"),
                        SymDim("body_diagonal4"),
                        SymDim("body_diagonal5"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                    optional=True,
                    enabled=self.spec.width == 12,
                ),
                SymbolicTensorSpec(
                    "body_rhs",
                    "float32",
                    (
                        SymDim("body_rhs0"),
                        SymDim("body_rhs1"),
                        SymDim("body_rhs2"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                    optional=True,
                    enabled=self.spec.width == 12,
                ),
                SymbolicTensorSpec(
                    "body_basis",
                    "float32",
                    (
                        SymDim("body_basis0"),
                        SymDim("body_basis1"),
                        SymDim("body_basis2"),
                        SymDim("body_basis3"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                    optional=True,
                    enabled=self.spec.width == 12,
                ),
                SymbolicTensorSpec(
                    "joint_offsets",
                    "int32",
                    (SymDim("joint_offsets0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "joint_entries",
                    "int32",
                    (SymDim("joint_entries0"),),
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
                ),
                SymbolicTensorSpec(
                    "joint_cross",
                    "float32",
                    (
                        SymDim("joint_cross0"),
                        SymDim("joint_cross1"),
                        SymDim("joint_cross2"),
                        SymDim("joint_cross3"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "grid_ids",
                    "int32",
                    (SymDim("grid_ids0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "layout",
                    "int32",
                    (SymDim("layout0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "pairs",
                    "int32",
                    (
                        SymDim("pairs0"),
                        SymDim("pairs1"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "pair_rows",
                    "int32",
                    (
                        SymDim("pair_rows0"),
                        SymDim("pair_rows1"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "contributions",
                    "int32",
                    (
                        SymDim("contributions0"),
                        SymDim("contributions1"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "sources",
                    "int32",
                    (SymDim("sources0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "ids",
                    "int32",
                    (
                        SymDim("ids0"),
                        SymDim("ids1"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "status",
                    "int32",
                    (SymDim("status0"),),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "factors",
                    "float32",
                    (
                        SymDim("factors0"),
                        SymDim("factors1"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
            ),
            enable_tvm_ffi=False,
        )

    def launch_config(self, workers: int) -> LaunchConfig:
        assert workers > 0
        return LaunchConfig(grid=(workers, 1, 1), block=(128, 1, 1))

    @cute.jit
    def launch(
        self,
        diagnostic: Addressable,
        inverse: CuteTensorLike,
        rows: CuteTensorLike,
        metadata: CuteTensorLike,
        coefficients: CuteTensorLike,
        rhs: CuteTensorLike,
        residual: CuteTensorLike,
        body_mode: CuteTensorLike,
        body_ranges: CuteTensorLike,
        body_inverse: CuteTensorLike,
        mass_matrix: CuteTensorLike | None,
        body_partial: CuteTensorLike | None,
        body_diagonal: CuteTensorLike | None,
        body_rhs: CuteTensorLike | None,
        body_basis: CuteTensorLike | None,
        joint_offsets: CuteTensorLike,
        joint_entries: CuteTensorLike,
        joint_ids: CuteTensorLike,
        joint_partial: CuteTensorLike,
        joint_cross: CuteTensorLike,
        grid_ids: CuteTensorLike,
        layout: CuteTensorLike,
        pairs: CuteTensorLike,
        pair_rows: CuteTensorLike,
        contributions: CuteTensorLike,
        sources: CuteTensorLike,
        ids: CuteTensorLike,
        status: Addressable,
        solver_soft: Int32,
        tri_count: Int32,
        workers: Int32,
        factors: Addressable,
        stream: CuteStreamLike,
    ) -> None:
        diagnostic_view: GMemReadWrite[I32] = GMemReadWrite(
            diagnostic, alignment_bytes=4
        )
        inverse_view: GMemReadWrite[F32] = GMemReadWrite(inverse, alignment_bytes=4)
        rows_view: GMemRead[I32] = GMemRead(rows, alignment_bytes=4)
        metadata_view: GMemReadWrite[I32] = GMemReadWrite(metadata, alignment_bytes=4)
        coefficients_view: GMemReadWrite[F32] = GMemReadWrite(
            coefficients, alignment_bytes=4
        )
        rhs_view: GMemWrite[F32] = GMemWrite(rhs, alignment_bytes=4)
        residual_view: GMemRead[F32] = GMemRead(residual, alignment_bytes=4)
        body_mode_view: GMemRead[I32] = GMemRead(body_mode, alignment_bytes=4)
        body_ranges_view: GMemRead[I32] = GMemRead(body_ranges, alignment_bytes=4)
        body_inverse_view: GMemRead[F32] = GMemRead(body_inverse, alignment_bytes=4)
        mass_matrix_views: tuple[GMemRead[F32], ...] = (
            (GMemRead(mass_matrix, alignment_bytes=4),)
            if mass_matrix is not None
            else ()
        )
        body_partial_views: tuple[GMemRead[F32], ...] = (
            (GMemRead(body_partial, alignment_bytes=4),)
            if body_partial is not None
            else ()
        )
        body_diagonal_views: tuple[GMemRead[F32], ...] = (
            (GMemRead(body_diagonal, alignment_bytes=4),)
            if body_diagonal is not None
            else ()
        )
        body_rhs_views: tuple[GMemRead[F32], ...] = (
            (GMemRead(body_rhs, alignment_bytes=4),) if body_rhs is not None else ()
        )
        body_basis_views: tuple[GMemRead[F32], ...] = (
            (GMemRead(body_basis, alignment_bytes=4),) if body_basis is not None else ()
        )
        joint_offsets_view: GMemRead[I32] = GMemRead(joint_offsets, alignment_bytes=4)
        joint_entries_view: GMemRead[I32] = GMemRead(joint_entries, alignment_bytes=4)
        joint_ids_view: GMemRead[I32] = GMemRead(joint_ids, alignment_bytes=4)
        joint_partial_view: GMemRead[F32] = GMemRead(joint_partial, alignment_bytes=4)
        joint_cross_view: GMemRead[F32] = GMemRead(joint_cross, alignment_bytes=4)
        grid_ids_view: GMemRead[I32] = GMemRead(grid_ids, alignment_bytes=4)
        layout_view: GMemRead[I32] = GMemRead(layout, alignment_bytes=4)
        pairs_view: GMemRead[I32] = GMemRead(pairs, alignment_bytes=4)
        pair_rows_view: GMemRead[I32] = GMemRead(pair_rows, alignment_bytes=4)
        contributions_view: GMemRead[I32] = GMemRead(contributions, alignment_bytes=4)
        sources_view: GMemRead[I32] = GMemRead(sources, alignment_bytes=4)
        ids_view: GMemRead[I32] = GMemRead(ids, alignment_bytes=4)
        status_view: GMemReadWrite[I32] = GMemReadWrite(status, alignment_bytes=4)
        factors_view: GMemRead[F32] = GMemRead(
            MaterialFactors(FactorSpec(), factors), alignment_bytes=4
        )
        diagnostic_component = AtomicFlags(self.spec, diagnostic.iterator)
        status_component = AtomicFlags(self.spec, status.iterator)
        self.kernel(
            diagnostic_view,
            inverse_view,
            rows_view,
            metadata_view,
            coefficients_view,
            rhs_view,
            residual_view,
            body_mode_view,
            body_ranges_view,
            body_inverse_view,
            mass_matrix_views,
            body_partial_views,
            body_diagonal_views,
            body_rhs_views,
            body_basis_views,
            joint_offsets_view,
            joint_entries_view,
            joint_ids_view,
            joint_partial_view,
            joint_cross_view,
            grid_ids_view,
            layout_view,
            pairs_view,
            pair_rows_view,
            contributions_view,
            sources_view,
            ids_view,
            status_view,
            solver_soft,
            tri_count,
            workers,
            factors_view,
            cute.size(grid_ids, mode=[0]),
            cute.size(ids, mode=[0]),
            diagnostic_component,
            status_component,
        ).launch(grid=(workers, 1, 1), block=(128, 1, 1), stream=stream)
        if cutlass.const_expr(self.spec.width == 12):
            assert len(body_basis_views) > 0
            if cute.size(joint_entries, mode=[0]) > 0:
                self.compact_cross(
                    rows_view,
                    metadata_view,
                    coefficients_view,
                    layout_view,
                    body_mode_view,
                    body_basis_views[0],
                    joint_offsets_view,
                    joint_entries_view,
                    joint_ids_view,
                    joint_cross_view,
                ).launch(
                    grid=(cute.size(body_mode, mode=[0]), 1, 1),
                    block=(256, 1, 1),
                    smem=576,
                    stream=stream,
                )

    @cute.kernel
    def kernel(
        self,
        diagnostic: GMemReadWrite[I32],
        inverse: GMemReadWrite[F32],
        rows: GMemRead[I32],
        metadata: GMemReadWrite[I32],
        coefficients: GMemReadWrite[F32],
        rhs: GMemWrite[F32],
        residual: GMemRead[F32],
        body_mode: GMemRead[I32],
        body_ranges: GMemRead[I32],
        body_inverse: GMemRead[F32],
        mass_matrix_views: tuple[GMemRead[F32], ...],
        body_partial_views: tuple[GMemRead[F32], ...],
        body_diagonal_views: tuple[GMemRead[F32], ...],
        body_rhs_views: tuple[GMemRead[F32], ...],
        body_basis_views: tuple[GMemRead[F32], ...],
        joint_offsets: GMemRead[I32],
        joint_entries: GMemRead[I32],
        joint_ids: GMemRead[I32],
        joint_partial: GMemRead[F32],
        joint_cross: GMemRead[F32],
        grid_ids: GMemRead[I32],
        layout: GMemRead[I32],
        pairs: GMemRead[I32],
        pair_rows: GMemRead[I32],
        contributions: GMemRead[I32],
        sources: GMemRead[I32],
        ids: GMemRead[I32],
        status: GMemReadWrite[I32],
        solver_soft: Int32,
        tri_count: Int32,
        workers: Int32,
        factors: GMemRead[F32],
        grid_count: Int32,
        id_count: Int32,
        diagnostic_component: AtomicFlags[NumericSpec],
        status_component: AtomicFlags[NumericSpec],
    ) -> None:
        diagnostic_flag: GMemWrite[I32] = GMemWrite(
            diagnostic_component, alignment_bytes=4
        )
        status_flag: GMemWrite[I32] = GMemWrite(status_component, alignment_bytes=4)
        tid = cute.arch.thread_idx()[0]
        thread = tid % 16
        first = 8 * cute.arch.block_idx()[0] + tid // 16
        for row in cutlass.range(
            first, cutlass.Int32(layout.load(2)), 8 * cute.arch.grid_dim()[0]
        ):
            if cutlass.Int32(status.load(0)) != 0 and row == 0 and (thread == 0):
                diagnostic_flag.store(cutlass.Int32(1), 0)
            if (
                row < cutlass.Int32(layout.load(2))
                and diagnostic.load((0, 0)) == 0
                and (cutlass.Int32(status.load(0)) == 0)
            ):
                vertex = geometry_row(layout, grid_count, id_count, row)
                for at in cutlass.range(
                    cutlass.Int32(rows.load(4 * row)) + thread,
                    cutlass.Int32(rows.load(4 * row + 1)),
                    16,
                ):
                    column = cutlass.Int32(metadata.load((at, 0)))
                    if column >= row:
                        numeric_block(
                            self.spec.width,
                            self.spec.reinforced,
                            body_diagonal_views,
                            mass_matrix_views,
                            body_mode,
                            body_partial_views,
                            body_ranges,
                            coefficients,
                            factors,
                            inverse,
                            metadata,
                            rows,
                            layout,
                            joint_cross,
                            joint_entries,
                            joint_ids,
                            joint_offsets,
                            joint_partial,
                            pairs,
                            pair_rows,
                            contributions,
                            sources,
                            tri_count,
                            row,
                            vertex,
                            at,
                            column,
                            grid_count,
                            id_count,
                            diagnostic_flag,
                            status_flag,
                        )
                if row >= cutlass.Int32(layout.load(1)) and thread < 3:
                    body, part = (
                        (row - cutlass.Int32(layout.load(1))) // (self.spec.width // 3),
                        (row - cutlass.Int32(layout.load(1))) % (self.spec.width // 3),
                    )
                    if cutlass.const_expr(self.spec.width == 12):
                        rhs.store(
                            body_rhs_views[0].load((0, body, 3 * part + thread)),
                            3 * row + thread,
                        )
                    else:
                        rhs.store(
                            residual.load((solver_soft + 2 * body + part, thread, 0)),
                            3 * row + thread,
                        )
                    for b in cutlass.range_constexpr(self.spec.width):
                        inverse.store(
                            body_inverse.load((body, 3 * part + thread, b, 0)),
                            (3 * row + thread, b),
                        )

    @cute.kernel
    def compact_cross(
        self,
        rows: GMemRead[I32],
        metadata: GMemReadWrite[I32],
        coefficients: GMemReadWrite[F32],
        layout: GMemRead[I32],
        mode: GMemRead[I32],
        basis: GMemRead[F32],
        offsets: GMemRead[I32],
        entries: GMemRead[I32],
        ids: GMemRead[I32],
        cross: GMemRead[F32],
    ) -> None:
        joint_affine_cross(
            rows,
            metadata,
            coefficients,
            layout.load(1),
            mode,
            basis,
            offsets,
            entries,
            ids,
            cross,
            cute.arch.block_idx()[0],
            cute.arch.thread_idx()[0],
        )
