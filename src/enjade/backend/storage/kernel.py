"""Precompiled typed views over externally supplied strided storage."""

from __future__ import annotations

from cutlass.cute import Int32, Int64, Pointer, Uint16
from kCuteDSL.aot import AotSpec, SymbolicTensorSpec, aot_kernel, variants
from kCuteDSL.core import CuteKernel, GMemRead, GMemWrite, LaunchConfig
from kCuteDSL.dsl import cute, cutlass
from kCuteDSL.types import F32, F64, I8, I16, I32, I64, U32, CuteStreamLike

from enjade.backend.storage.spec import ConversionSpec, IndexSpec, WordSpec

_SIGNED = {8: cutlass.Int8, 16: cutlass.Int16, 32: cutlass.Int32, 64: cutlass.Int64}
_UNSIGNED = {
    8: cutlass.Uint8,
    16: cutlass.Uint16,
    32: cutlass.Uint32,
    64: cutlass.Uint64,
}
_NUMERIC = {
    "int32": cutlass.Int32,
    "int64": cutlass.Int64,
    "float32": cutlass.Float32,
    "float64": cutlass.Float64,
    "uint16": cutlass.Uint16,
    "uint32": cutlass.Uint32,
}


@aot_kernel("storage_fill")
@variants(WordSpec(8), WordSpec(16), WordSpec(32), WordSpec(64))
class FillKernel(CuteKernel[WordSpec]):
    @classmethod
    def default_spec(cls) -> WordSpec:
        return WordSpec(8)

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name=f"fill_int{self.spec.bits}",
            tensors=(
                SymbolicTensorSpec(
                    "output", "pointer", (), self.spec.bits // 8, "write"
                ),
            ),
            enable_tvm_ffi=False,
        )

    def launch_config(self, n: int) -> LaunchConfig:
        assert n > 0
        return LaunchConfig(grid=((n + 1024 - 1) // 1024, 1, 1), block=(256, 1, 1))

    @cute.jit
    def launch(
        self,
        output: Pointer,
        rows: Int32,
        columns: Int32,
        row_stride: Int64,
        column_stride: Int64,
        bits: Int64,
        stream: CuteStreamLike,
    ) -> None:
        n = rows * columns
        if n > 0:
            output_view: GMemWrite[I8 | I16 | I32 | I64] = GMemWrite(
                cute.make_tensor(
                    cute.recast_ptr(output, dtype=_SIGNED[self.spec.bits]),
                    cute.make_layout(
                        ((rows - 1) * row_stride + (columns - 1) * column_stride + 1,)
                    ),
                ),
                alignment_bytes=self.spec.bits // 8,
            )
            self.kernel(
                output_view, rows, columns, row_stride, column_stride, bits
            ).launch(
                grid=(cute.ceil_div(n, 1024), 1, 1), block=(256, 1, 1), stream=stream
            )

    @cute.kernel
    def kernel(
        self,
        output: GMemWrite[I8 | I16 | I32 | I64],
        rows: Int32,
        columns: Int32,
        row_stride: Int64,
        column_stride: Int64,
        bits: Int64,
    ) -> None:
        block = cute.arch.block_idx()[0]
        thread = cute.arch.thread_idx()[0]
        value = _UNSIGNED[self.spec.bits](bits).bitcast(_SIGNED[self.spec.bits])
        for lane in cutlass.range(thread, 1024, 256):
            i = block * 1024 + lane
            if i < rows * columns:
                if column_stride == 1 and (rows == 1 or row_stride == columns):
                    output.store(value, i)
                else:
                    output.store(
                        value,
                        (i // columns) * row_stride + (i % columns) * column_stride,
                    )


@aot_kernel("storage_copy")
@variants(WordSpec(8), WordSpec(16), WordSpec(32), WordSpec(64))
class CopyKernel(CuteKernel[WordSpec]):
    @classmethod
    def default_spec(cls) -> WordSpec:
        return WordSpec(8)

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name=f"copy_int{self.spec.bits}",
            tensors=(
                SymbolicTensorSpec(
                    "source", "pointer", (), self.spec.bits // 8, "read"
                ),
                SymbolicTensorSpec(
                    "target", "pointer", (), self.spec.bits // 8, "write"
                ),
            ),
            enable_tvm_ffi=False,
        )

    def launch_config(self, n: int) -> LaunchConfig:
        assert n > 0
        return LaunchConfig(grid=((n + 1024 - 1) // 1024, 1, 1), block=(256, 1, 1))

    @cute.jit
    def launch(
        self,
        source: Pointer,
        target: Pointer,
        rows: Int32,
        columns: Int32,
        source_row: Int64,
        source_column: Int64,
        target_row: Int64,
        target_column: Int64,
        stream: CuteStreamLike,
    ) -> None:
        n = rows * columns
        if n > 0:
            source_view: GMemRead[I8 | I16 | I32 | I64] = GMemRead(
                cute.make_tensor(
                    cute.recast_ptr(source, dtype=_SIGNED[self.spec.bits]),
                    cute.make_layout(
                        ((rows - 1) * source_row + (columns - 1) * source_column + 1,)
                    ),
                ),
                alignment_bytes=self.spec.bits // 8,
            )
            target_view: GMemWrite[I8 | I16 | I32 | I64] = GMemWrite(
                cute.make_tensor(
                    cute.recast_ptr(target, dtype=_SIGNED[self.spec.bits]),
                    cute.make_layout(
                        ((rows - 1) * target_row + (columns - 1) * target_column + 1,)
                    ),
                ),
                alignment_bytes=self.spec.bits // 8,
            )
            self.kernel(
                source_view,
                target_view,
                rows,
                columns,
                source_row,
                source_column,
                target_row,
                target_column,
            ).launch(
                grid=(cute.ceil_div(n, 1024), 1, 1), block=(256, 1, 1), stream=stream
            )

    @cute.kernel
    def kernel(
        self,
        source: GMemRead[I8 | I16 | I32 | I64],
        target: GMemWrite[I8 | I16 | I32 | I64],
        rows: Int32,
        columns: Int32,
        source_row: Int64,
        source_column: Int64,
        target_row: Int64,
        target_column: Int64,
    ) -> None:
        block = cute.arch.block_idx()[0]
        thread = cute.arch.thread_idx()[0]
        for lane in cutlass.range(thread, 1024, 256):
            i = block * 1024 + lane
            if i < rows * columns:
                if (
                    source_column == 1
                    and target_column == 1
                    and (rows == 1 or (source_row == columns and target_row == columns))
                ):
                    target.store(source.load(i), i)
                else:
                    row, col = i // columns, i % columns
                    target.store(
                        source.load(row * source_row + col * source_column),
                        row * target_row + col * target_column,
                    )


@aot_kernel("storage_cast")
@variants(
    ConversionSpec("float64", "float32"),
    ConversionSpec("float32", "float64"),
    ConversionSpec("int64", "int32"),
    ConversionSpec("int32", "float32"),
    ConversionSpec("int32", "uint16"),
    ConversionSpec("int32", "uint32"),
)
class CastKernel(CuteKernel[ConversionSpec]):
    @classmethod
    def default_spec(cls) -> ConversionSpec:
        return ConversionSpec("float64", "float32")

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name=f"cast_{self.spec.source}_{self.spec.target}",
            tensors=(
                SymbolicTensorSpec(
                    "input_ptr",
                    "pointer",
                    (),
                    _NUMERIC[self.spec.source].width // 8,
                    "read",
                ),
                SymbolicTensorSpec(
                    "output_ptr",
                    "pointer",
                    (),
                    _NUMERIC[self.spec.target].width // 8,
                    "write",
                ),
            ),
            enable_tvm_ffi=False,
        )

    def launch_config(self, n: int) -> LaunchConfig:
        assert n > 0
        return LaunchConfig(grid=((n + 128 - 1) // 128, 1, 1), block=(128, 1, 1))

    @cute.jit
    def launch(
        self,
        input_ptr: Pointer,
        output_ptr: Pointer,
        length: Int32,
        input_stride: Int64,
        output_stride: Int64,
        stream: CuteStreamLike,
    ) -> None:
        n = length
        if n > 0:
            input_ptr_view: GMemRead[I32 | I64 | F32 | F64] = GMemRead(
                cute.make_tensor(
                    cute.recast_ptr(input_ptr, dtype=_NUMERIC[self.spec.source]),
                    cute.make_layout((length,), stride=(input_stride,)),
                ),
                alignment_bytes=_NUMERIC[self.spec.source].width // 8,
            )
            output_ptr_view: GMemWrite[I32 | U32 | Uint16 | F32 | F64] = GMemWrite(
                cute.make_tensor(
                    cute.recast_ptr(output_ptr, dtype=_NUMERIC[self.spec.target]),
                    cute.make_layout((length,), stride=(output_stride,)),
                ),
                alignment_bytes=_NUMERIC[self.spec.target].width // 8,
            )
            self.kernel(input_ptr_view, output_ptr_view, length).launch(
                grid=(cute.ceil_div(n, 128), 1, 1), block=(128, 1, 1), stream=stream
            )

    @cute.kernel
    def kernel(
        self,
        input_ptr: GMemRead[I32 | I64 | F32 | F64],
        output_ptr: GMemWrite[I32 | U32 | Uint16 | F32 | F64],
        length: Int32,
    ) -> None:
        index = cute.arch.block_idx()[0] * 128 + cute.arch.thread_idx()[0]
        if index < length:
            output_ptr.store(_NUMERIC[self.spec.target](input_ptr.load(index)), index)


@aot_kernel("storage_range")
class RangeKernel(CuteKernel[IndexSpec]):
    @classmethod
    def default_spec(cls) -> IndexSpec:
        return IndexSpec()

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="range",
            tensors=(SymbolicTensorSpec("output", "pointer", (), 4, "write"),),
            enable_tvm_ffi=False,
        )

    def launch_config(self, n: int) -> LaunchConfig:
        assert n > 0
        return LaunchConfig(grid=((n + 128 - 1) // 128, 1, 1), block=(128, 1, 1))

    @cute.jit
    def launch(
        self,
        output: Pointer,
        length: Int32,
        stride: Int64,
        reverse: Int32,
        stream: CuteStreamLike,
    ) -> None:
        n = length
        if n > 0:
            output_view: GMemWrite[I32] = GMemWrite(
                cute.make_tensor(
                    cute.recast_ptr(output, dtype=cutlass.Int32),
                    cute.make_layout((length,), stride=(stride,)),
                ),
                alignment_bytes=4,
            )
            self.kernel(output_view, length, reverse).launch(
                grid=(cute.ceil_div(n, 128), 1, 1), block=(128, 1, 1), stream=stream
            )

    @cute.kernel
    def kernel(self, output: GMemWrite[I32], length: Int32, reverse: Int32) -> None:
        index = cute.arch.block_idx()[0] * 128 + cute.arch.thread_idx()[0]
        if index < length:
            output.store(length - 1 - index if reverse != 0 else index, index)


@aot_kernel("storage_gather")
class GatherKernel(CuteKernel[IndexSpec]):
    @classmethod
    def default_spec(cls) -> IndexSpec:
        return IndexSpec()

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="gather",
            tensors=(
                SymbolicTensorSpec("source", "pointer", (), 4, "read"),
                SymbolicTensorSpec("order", "pointer", (), 4, "read"),
                SymbolicTensorSpec("target", "pointer", (), 4, "write"),
            ),
            enable_tvm_ffi=False,
        )

    def launch_config(self, n: int) -> LaunchConfig:
        assert n > 0
        return LaunchConfig(grid=((n + 128 - 1) // 128, 1, 1), block=(128, 1, 1))

    @cute.jit
    def launch(
        self,
        source: Pointer,
        order: Pointer,
        target: Pointer,
        rows: Int32,
        width: Int32,
        count: Int32,
        source_row: Int64,
        source_column: Int64,
        order_stride: Int64,
        target_row: Int64,
        target_column: Int64,
        stream: CuteStreamLike,
    ) -> None:
        n = count * width
        if n > 0:
            source_view: GMemRead[I32] = GMemRead(
                cute.make_tensor(
                    cute.recast_ptr(source, dtype=cutlass.Int32),
                    cute.make_layout((rows, width), stride=(source_row, source_column)),
                ),
                alignment_bytes=4,
            )
            order_view: GMemRead[I32] = GMemRead(
                cute.make_tensor(
                    cute.recast_ptr(order, dtype=cutlass.Int32),
                    cute.make_layout((count,), stride=(order_stride,)),
                ),
                alignment_bytes=4,
            )
            target_view: GMemWrite[I32] = GMemWrite(
                cute.make_tensor(
                    cute.recast_ptr(target, dtype=cutlass.Int32),
                    cute.make_layout(
                        (count, width), stride=(target_row, target_column)
                    ),
                ),
                alignment_bytes=4,
            )
            self.kernel(source_view, order_view, target_view, width, count).launch(
                grid=(cute.ceil_div(n, 128), 1, 1), block=(128, 1, 1), stream=stream
            )

    @cute.kernel
    def kernel(
        self,
        source: GMemRead[I32],
        order: GMemRead[I32],
        target: GMemWrite[I32],
        width: Int32,
        count: Int32,
    ) -> None:
        index = cute.arch.block_idx()[0] * 128 + cute.arch.thread_idx()[0]
        if index < count * width:
            row, col = index // width, index % width
            target.store(source.load((order.load(row), col)), (row, col))
