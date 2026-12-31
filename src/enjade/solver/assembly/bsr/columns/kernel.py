"""Publish sorted BSR columns and material references."""

from cutlass.cute import Int32
from kCuteDSL.aot import AotSpec, SymbolicTensorSpec, SymDim, aot_kernel
from kCuteDSL.core import CuteKernel, GMemRead, GMemReadWrite, GMemWrite, LaunchConfig
from kCuteDSL.dsl import cute, cutlass
from kCuteDSL.types import F32, I32, U32, CuteStreamLike, CuteTensorLike

from enjade.backend.device.spec import Addressable
from enjade.core.fields.spec import Field
from enjade.solver.assembly.bsr.columns.common import find_column
from enjade.solver.assembly.bsr.columns.components import ColumnFlags, DiagnosticCounter
from enjade.solver.assembly.bsr.columns.spec import ColumnsSpec


@aot_kernel("assembly_bsr_runtime_columns")
class ColumnsKernel(CuteKernel[ColumnsSpec]):
    @classmethod
    def default_spec(cls) -> ColumnsSpec:
        return ColumnsSpec()

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="assembly_bsr_runtime_columns",
            tensors=(
                SymbolicTensorSpec(
                    "rows",
                    "int32",
                    (SymDim("rows0"),),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "metadata",
                    "int32",
                    (SymDim("metadata0"), SymDim("metadata1")),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "bits",
                    "uint32",
                    (SymDim("bits0"), SymDim("bits1")),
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
                    "control",
                    "int32",
                    (SymDim("control0"), SymDim("control1")),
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
                    "pairs",
                    "int32",
                    (SymDim("pairs0"), SymDim("pairs1")),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "pair_rows",
                    "int32",
                    (SymDim("pair_rows0"), SymDim("pair_rows1")),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
            ),
            enable_tvm_ffi=False,
        )

    def launch_config(self, n: int) -> LaunchConfig:
        assert n > 0
        return LaunchConfig(grid=((n + 3) // 4, 1, 1), block=(128, 1, 1))

    @cute.jit
    def launch(
        self,
        rows: Addressable,
        metadata: CuteTensorLike,
        bits: CuteTensorLike,
        diagnostic: Addressable,
        control: CuteTensorLike,
        integers: CuteTensorLike,
        pairs: CuteTensorLike,
        pair_rows: CuteTensorLike,
        body_parts: Int32,
        tasks: Int32,
        stream: CuteStreamLike,
    ) -> None:
        n = cute.size(bits, mode=[0])
        if n > 0:
            rows_view: GMemReadWrite[I32] = GMemReadWrite(rows, alignment_bytes=4)
            metadata_view: GMemReadWrite[I32] = GMemReadWrite(
                metadata, alignment_bytes=4
            )
            bits_view: GMemRead[U32] = GMemRead(bits, alignment_bytes=4)
            diagnostic_view: GMemReadWrite[I32] = GMemReadWrite(
                diagnostic, alignment_bytes=4
            )
            control_view: GMemRead[I32] = GMemRead(control, alignment_bytes=4)
            integers_view: GMemRead[I32] = GMemRead(integers, alignment_bytes=4)
            pairs_view: GMemRead[I32] = GMemRead(pairs, alignment_bytes=4)
            pair_rows_view: GMemRead[I32] = GMemRead(pair_rows, alignment_bytes=4)
            flags = ColumnFlags(self.spec, rows.iterator, diagnostic.iterator)
            self.kernel(
                rows_view,
                metadata_view,
                bits_view,
                diagnostic_view,
                control_view,
                integers_view,
                pairs_view,
                pair_rows_view,
                flags,
                body_parts,
                tasks,
                cutlass.Int32(cute.size(rows, mode=[0])),
                cutlass.Int32(cute.size(bits, mode=[1])),
            ).launch(grid=(cute.ceil_div(n, 4), 1, 1), block=(128, 1, 1), stream=stream)

    @cute.kernel
    def kernel(
        self,
        rows: GMemReadWrite[I32],
        metadata: GMemReadWrite[I32],
        bits: GMemRead[U32],
        diagnostic: GMemReadWrite[I32],
        control: GMemRead[I32],
        integers: GMemRead[I32],
        pairs: GMemRead[I32],
        pair_rows: GMemRead[I32],
        flags: ColumnFlags,
        body_parts: Int32,
        tasks: Int32,
        rows_extent0: Int32,
        bits_extent1: Int32,
    ) -> None:
        thread = cute.arch.thread_idx()[0] % 32
        row = (
            cute.arch.block_idx()[0] * cute.arch.block_dim()[0]
            + cute.arch.thread_idx()[0]
        ) // 32
        if row < (rows_extent0 - 1) // 4:
            soft = cutlass.Int32(integers.load((0, Field.soft_vertex_count)))
            nodes = soft + body_parts * cutlass.Int32(
                integers.load((0, Field.body_count))
            )
            words = cute.ceil_div(nodes, 32)
            if (
                diagnostic.load((0, 0)) == 0
                and (
                    cutlass.Int32(control.load((0, 3))) != 0
                    or cutlass.Int32(control.load((0, 0))) <= 1
                )
                and (cutlass.Int32(rows.load(4 * row + 3)) & 1 != 0)
            ):
                carry = cutlass.Int32(rows.load(4 * row))
                rigid = nodes - soft
                full_floats = 9 * (tasks + nodes * rigid) + 1 & ~1
                masked = row < soft and bits_extent1 > words
                mask = cutlass.Uint32(0)
                if masked:
                    mask = cutlass.Uint32(bits.load((row, words)))
                start = cutlass.Int32(0)
                while mask != 0 if masked else start < words:
                    base = start
                    if masked:
                        base = 32 * cutlass.Int32(cute.arch.clz(cute.arch.brev(mask)))
                        mask &= mask - cutlass.Uint32(1)
                    start = base + 32
                    word = cutlass.Uint32(
                        bits.load((row, base + thread))
                        if base + thread < words
                        else cutlass.Uint32(0)
                    )
                    if cute.arch.vote_any_sync(word != 0):
                        count = cutlass.Int32(cute.arch.popc(word))
                        inclusive = count
                        for level in cutlass.range_constexpr(5):
                            prev = cute.arch.shuffle_sync_up(
                                inclusive, 1 << level, mask_and_clamp=0
                            )
                            if thread >= 1 << level:
                                inclusive += prev
                        at = carry + inclusive - count
                        carry += cute.arch.shuffle_sync(inclusive, 31)
                        while word != 0:
                            column = cutlass.Int32(
                                (base + thread) * 32
                                + cute.arch.clz(cute.arch.brev(word))
                            )
                            word &= word - cutlass.Uint32(1)
                            metadata.store(column, (at, 0))
                            if row < soft and column > row and (column < soft):
                                flags.mark_upper(column)
                            if column >= row:
                                full = column >= soft
                                offset = (
                                    9 * (tasks + row * rigid + column - soft)
                                    if full
                                    else full_floats + 6 * at
                                )
                                metadata.store(
                                    offset << 2 | (0 if full else 2), (at, 1)
                                )
                            at += 1
                if row < soft and tasks > 0:
                    cute.arch.sync_warp()
                    begin = cutlass.Int32(rows.load(4 * row))
                    end = cutlass.Int32(rows.load(4 * row + 1))
                    for task in cutlass.range(
                        pair_rows.load((row, 0)) + thread, pair_rows.load((row, 1)), 32
                    ):
                        peer = cutlass.Int32(pairs.load((task, 1)))
                        if peer != row:
                            target = find_column(metadata, begin, end, peer)
                            missing = target == end
                            if not missing:
                                missing = (
                                    cutlass.Int32(metadata.load((target, 0))) != peer
                                )
                            if missing:
                                flags.missing()
                            else:
                                metadata.store(task * 9 << 2, (target, 1))


@aot_kernel("assembly_bsr_runtime_references")
class ReferencesKernel(CuteKernel[ColumnsSpec]):
    @classmethod
    def default_spec(cls) -> ColumnsSpec:
        return ColumnsSpec()

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="assembly_bsr_runtime_references",
            tensors=(
                SymbolicTensorSpec(
                    "contact_ends",
                    "int32",
                    (SymDim("contact_ends0"), SymDim("contact_ends1")),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "metadata",
                    "int32",
                    (SymDim("metadata0"), SymDim("metadata1")),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "coefficients",
                    "float32",
                    (SymDim("coefficients0"),),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "control",
                    "int32",
                    (SymDim("control0"), SymDim("control1")),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "numeric_counts",
                    "int32",
                    (SymDim("numeric_counts0"), SymDim("numeric_counts1")),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "contact_sources",
                    "int32",
                    (SymDim("contact_sources0"), SymDim("contact_sources1")),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "corner_masks",
                    "int32",
                    (SymDim("corner_masks0"), SymDim("corner_masks1")),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "reserve",
                    "int32",
                    (SymDim("reserve0"),),
                    4,
                    "read",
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
                    "diagnostic",
                    "int32",
                    (SymDim("diagnostic0"), SymDim("diagnostic1")),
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
                    "cursor",
                    "int32",
                    (SymDim("cursor0"), SymDim("cursor1")),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "births",
                    "int32",
                    (SymDim("births0"), SymDim("births1")),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "contact_offsets",
                    "int32",
                    (SymDim("contact_offsets0"), SymDim("contact_offsets1")),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
            ),
            enable_tvm_ffi=False,
        )

    def launch_config(self, n: int) -> LaunchConfig:
        assert n > 0
        return LaunchConfig(grid=((n + 3) // 4, 1, 1), block=(128, 1, 1))

    @cute.jit
    def launch(
        self,
        contact_ends: CuteTensorLike,
        metadata: CuteTensorLike,
        coefficients: CuteTensorLike,
        control: CuteTensorLike,
        numeric_counts: CuteTensorLike,
        contact_sources: CuteTensorLike,
        corner_masks: CuteTensorLike,
        reserve: CuteTensorLike,
        rows: CuteTensorLike,
        diagnostic: Addressable,
        integers: CuteTensorLike,
        cursor: CuteTensorLike,
        births: CuteTensorLike,
        contact_offsets: CuteTensorLike,
        stream: CuteStreamLike,
    ) -> None:
        n = (cute.size(rows, mode=[0]) - 1) // 4
        if n > 0:
            contact_ends_view: GMemRead[I32] = GMemRead(contact_ends, alignment_bytes=4)
            metadata_view: GMemReadWrite[I32] = GMemReadWrite(
                metadata, alignment_bytes=4
            )
            coefficients_view: GMemWrite[F32] = GMemWrite(
                coefficients, alignment_bytes=4
            )
            control_view: GMemRead[I32] = GMemRead(control, alignment_bytes=4)
            numeric_counts_view: GMemWrite[I32] = GMemWrite(
                numeric_counts, alignment_bytes=4
            )
            contact_sources_view: GMemRead[I32] = GMemRead(
                contact_sources, alignment_bytes=4
            )
            corner_masks_view: GMemRead[I32] = GMemRead(corner_masks, alignment_bytes=4)
            reserve_view: GMemRead[I32] = GMemRead(reserve, alignment_bytes=4)
            rows_view: GMemRead[I32] = GMemRead(rows, alignment_bytes=4)
            diagnostic_view: GMemReadWrite[I32] = GMemReadWrite(
                diagnostic, alignment_bytes=4
            )
            integers_view: GMemRead[I32] = GMemRead(integers, alignment_bytes=4)
            cursor_view: GMemRead[I32] = GMemRead(cursor, alignment_bytes=4)
            births_view: GMemWrite[I32] = GMemWrite(births, alignment_bytes=4)
            contact_offsets_view: GMemRead[I32] = GMemRead(
                contact_offsets, alignment_bytes=4
            )
            diagnostic_counter = DiagnosticCounter(self.spec, diagnostic.iterator)
            self.kernel(
                contact_ends_view,
                metadata_view,
                coefficients_view,
                control_view,
                numeric_counts_view,
                contact_sources_view,
                corner_masks_view,
                reserve_view,
                rows_view,
                diagnostic_view,
                integers_view,
                cursor_view,
                births_view,
                contact_offsets_view,
                diagnostic_counter,
                cutlass.Int32(cute.size(rows, mode=[0])),
                cutlass.Int32(cute.size(cursor, mode=[1])),
            ).launch(grid=(cute.ceil_div(n, 4), 1, 1), block=(128, 1, 1), stream=stream)

    @cute.kernel
    def kernel(
        self,
        contact_ends: GMemRead[I32],
        metadata: GMemReadWrite[I32],
        coefficients: GMemWrite[F32],
        control: GMemRead[I32],
        numeric_counts: GMemWrite[I32],
        contact_sources: GMemRead[I32],
        corner_masks: GMemRead[I32],
        reserve: GMemRead[I32],
        rows: GMemRead[I32],
        diagnostic: GMemReadWrite[I32],
        integers: GMemRead[I32],
        cursor: GMemRead[I32],
        births: GMemWrite[I32],
        contact_offsets: GMemRead[I32],
        diagnostic_counter: DiagnosticCounter,
        rows_extent0: Int32,
        cursor_extent1: Int32,
    ) -> None:
        thread = cute.arch.thread_idx()[0] % 32
        row = (
            cute.arch.block_idx()[0] * cute.arch.block_dim()[0]
            + cute.arch.thread_idx()[0]
        ) // 32
        if row < (rows_extent0 - 1) // 4:
            soft_row = row < cutlass.Int32(integers.load((0, Field.soft_vertex_count)))
            kept = cutlass.Int32(0)
            empty = cutlass.Boolean(False)
            if soft_row and diagnostic.load((0, 0)) == 0:
                begin = cutlass.Int32(reserve.load(3 * cursor_extent1 + row))
                end = cutlass.Int32(contact_ends.load((0, row)))
                first = cutlass.Int32(contact_offsets.load((0, row)))
                for start in cutlass.range(first, end, 32):
                    code = cutlass.Int32(-1)
                    active = cutlass.Boolean(False)
                    if start + thread < end:
                        code = cutlass.Int32(contact_sources.load((0, start + thread)))
                        if code >= 0:
                            active = (
                                corner_masks.load((0, code // 4)) & 1 << code % 4 != 0
                            )
                    mask = cutlass.Uint32(cute.arch.vote_ballot_sync(active))
                    if active:
                        rank = cutlass.Int32(
                            cute.arch.popc(
                                mask & (cutlass.Uint32(1) << thread) - cutlass.Uint32(1)
                            )
                        )
                        births.store(code, (0, begin + kept + rank))
                    kept += cutlass.Int32(cute.arch.popc(mask))
                empty = kept == 0 and first != end
                if thread == 0:
                    numeric_counts.store(kept, (0, row + 1))
            changed = (
                cutlass.Int32(control.load((0, 3))) != 0
                or cutlass.Int32(control.load((0, 0))) <= 1
            ) and cutlass.Int32(rows.load(4 * row + 3)) & 3 != 0
            if diagnostic.load((0, 0)) == 0 and (changed or empty):
                for at in cutlass.range(
                    cutlass.Int32(rows.load(4 * row)) + thread,
                    cutlass.Int32(rows.load(4 * row + 1)),
                    32,
                ):
                    column = cutlass.Int32(metadata.load((at, 0)))
                    if empty and column > row:
                        reference = cutlass.Int32(metadata.load((at, 1)))
                        if reference & 2 != 0 or column >= cutlass.Int32(
                            integers.load((0, Field.soft_vertex_count))
                        ):
                            for k in cutlass.range(6 if reference & 2 != 0 else 9):
                                coefficients.store(
                                    cutlass.Float32(0), (reference >> 2) + k
                                )
                    if changed and column < row:
                        destination = find_column(
                            metadata,
                            cutlass.Int32(rows.load(4 * column)),
                            cutlass.Int32(rows.load(4 * column + 1)),
                            row,
                        )
                        missing = destination == cutlass.Int32(
                            rows.load(4 * column + 1)
                        )
                        if not missing:
                            missing = (
                                cutlass.Int32(metadata.load((destination, 0))) != row
                            )
                        if missing:
                            diagnostic_counter.missing()
                            metadata.store(0, (at, 1))
                        else:
                            metadata.store(
                                cutlass.Int32(metadata.load((destination, 1))) | 1,
                                (at, 1),
                            )
