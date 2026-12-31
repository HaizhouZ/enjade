"""AOT preparation over strided key, permutation and scan storage."""

from __future__ import annotations

from cutlass.cute import Int32, Int64, Pointer
from kCuteDSL.aot import AotSpec, SymbolicTensorSpec, aot_kernel, variants
from kCuteDSL.core import CuteKernel, GMemRead, GMemReadWrite, GMemWrite, LaunchConfig
from kCuteDSL.dsl import cute, cutlass
from kCuteDSL.types import I32, I64, U32, CuteStreamLike

from enjade.backend.preparation.common import (
    before,
    block_sort,
    scan_prefix,
    unique_start,
)
from enjade.backend.preparation.components import GroupOutput
from enjade.backend.preparation.spec import OrderSpec, ScanSpec
from enjade.backend.preparation.workspace import KeyWorkspace


@aot_kernel("preparation_order_block")
@variants(OrderSpec(32), OrderSpec(64))
class OrderBlockKernel(CuteKernel[OrderSpec]):
    @classmethod
    def default_spec(cls) -> OrderSpec:
        return OrderSpec(32)

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name=f"order_block_{self.spec.bits}",
            tensors=(
                SymbolicTensorSpec("keys", "pointer", (), 1, "read"),
                SymbolicTensorSpec("order", "pointer", (), 1, "write"),
            ),
            enable_tvm_ffi=False,
        )

    def launch_config(self, n: int, width: int = 1) -> LaunchConfig:
        assert n > 0
        return LaunchConfig(
            grid=((n + 127) // 128, 1, 1),
            block=(128, 1, 1),
            smem_bytes=128 * width * (self.spec.bits // 8),
        )

    @cute.jit
    def launch(
        self,
        keys: Pointer,
        order: Pointer,
        n: Int32,
        width: Int32,
        key_row: Int64,
        key_col: Int64,
        order_stride: Int64,
        stream: CuteStreamLike,
    ) -> None:
        if n > 0:
            keys_view: GMemRead[U32 | I64] = GMemRead(
                cute.make_tensor(
                    cute.recast_ptr(
                        keys,
                        dtype=cutlass.Int64 if self.spec.bits == 64 else cutlass.Uint32,
                    ),
                    cute.make_layout((n, width), stride=(key_row, key_col)),
                ),
                alignment_bytes=1,
            )
            order_view: GMemWrite[I32] = GMemWrite(
                cute.make_tensor(
                    cute.recast_ptr(order, dtype=cutlass.Int32),
                    cute.make_layout((n,), stride=(order_stride,)),
                ),
                alignment_bytes=1,
            )
            self.kernel(keys_view, order_view, n, width).launch(
                grid=(cute.ceil_div(n, 128), 1, 1),
                block=(128, 1, 1),
                smem=128 * width * (self.spec.bits // 8),
                stream=stream,
            )

    @cute.kernel
    def kernel(
        self, keys: GMemRead[U32 | I64], order: GMemWrite[I32], n: Int32, width: Int32
    ) -> None:
        packed = cutlass.const_expr(self.spec.bits == 64)
        block = cute.arch.block_idx()[0]
        lane = cute.arch.thread_idx()[0]
        indices = cute.make_tensor(
            cute.arch.alloc_smem(cutlass.Int32, 128), cute.make_layout((128,))
        )
        local_keys = cute.make_tensor(
            cute.arch.get_dyn_smem(cutlass.Int64 if packed else cutlass.Uint32),
            cute.make_layout((128, width), stride=(width, 1)),
        )
        i = block * 128 + lane
        with KeyWorkspace(self.spec, local_keys) as workspace:
            with workspace.produce_stage() as write:
                for field in cutlass.range(width):
                    value = (
                        cutlass.Int64(0x7FFFFFFFFFFFFFFF)
                        if packed
                        else cutlass.Uint32(0xFFFFFFFF)
                    )
                    if i < n:
                        value = (
                            cutlass.Int64(keys.load((i, field)))
                            if packed
                            else cutlass.Uint32(keys.load((i, field)))
                        )
                    write.store(value, (lane, field))
            indices[lane] = lane
            cute.arch.sync_threads()
            with workspace.consume_stage() as read:
                block_sort(
                    read.as_read_view(),
                    indices,
                    min(128, n - block * 128),
                    width,
                    packed,
                )
        if i < n:
            order.store(block * 128 + indices[lane], i)


@aot_kernel("preparation_order_merge")
@variants(OrderSpec(32), OrderSpec(64))
class OrderMergeKernel(CuteKernel[OrderSpec]):
    @classmethod
    def default_spec(cls) -> OrderSpec:
        return OrderSpec(32)

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name=f"order_merge_{self.spec.bits}",
            tensors=(
                SymbolicTensorSpec("keys", "pointer", (), 1, "read"),
                SymbolicTensorSpec("input_ptr", "pointer", (), 1, "read"),
                SymbolicTensorSpec("output_ptr", "pointer", (), 1, "write"),
            ),
            enable_tvm_ffi=False,
        )

    def launch_config(self, n: int, width: int = 1) -> LaunchConfig:
        assert n > 0
        return LaunchConfig(
            grid=((n + 127) // 128, 1, 1), block=(128, 1, 1), smem_bytes=0
        )

    @cute.jit
    def launch(
        self,
        keys: Pointer,
        input_ptr: Pointer,
        output_ptr: Pointer,
        n: Int32,
        width: Int32,
        key_row: Int64,
        key_col: Int64,
        input_stride: Int64,
        output_stride: Int64,
        half: Int32,
        stream: CuteStreamLike,
    ) -> None:
        if n > 0:
            keys_view: GMemRead[U32 | I64] = GMemRead(
                cute.make_tensor(
                    cute.recast_ptr(
                        keys,
                        dtype=cutlass.Int64 if self.spec.bits == 64 else cutlass.Uint32,
                    ),
                    cute.make_layout((n, width), stride=(key_row, key_col)),
                ),
                alignment_bytes=1,
            )
            input_ptr_view: GMemRead[I32] = GMemRead(
                cute.make_tensor(
                    cute.recast_ptr(input_ptr, dtype=cutlass.Int32),
                    cute.make_layout((n,), stride=(input_stride,)),
                ),
                alignment_bytes=1,
            )
            output_ptr_view: GMemWrite[I32] = GMemWrite(
                cute.make_tensor(
                    cute.recast_ptr(output_ptr, dtype=cutlass.Int32),
                    cute.make_layout((n,), stride=(output_stride,)),
                ),
                alignment_bytes=1,
            )
            self.kernel(
                keys_view, input_ptr_view, output_ptr_view, n, width, half
            ).launch(
                grid=(cute.ceil_div(n, 128), 1, 1),
                block=(128, 1, 1),
                smem=0,
                stream=stream,
            )

    @cute.kernel
    def kernel(
        self,
        keys: GMemRead[U32 | I64],
        input_ptr: GMemRead[I32],
        output_ptr: GMemWrite[I32],
        n: Int32,
        width: Int32,
        half: Int32,
    ) -> None:
        packed = cutlass.const_expr(self.spec.bits == 64)
        i = cute.arch.block_idx()[0] * 128 + cute.arch.thread_idx()[0]
        if i < n:
            start = i // (2 * half) * (2 * half)
            middle = min(start + half, n)
            end = min(start + 2 * half, n)
            left = cutlass.Int32(middle if i < middle else start)
            right = cutlass.Int32(end if i < middle else middle)
            base = left
            own = start if i < middle else middle
            identity = cutlass.Int32(input_ptr.load(i))
            while left < right:
                mid = (left + right) // 2
                precedes = cutlass.Boolean(False)
                if packed:
                    candidate = cutlass.Int32(input_ptr.load(mid))
                    other = cutlass.Int64(keys.load((candidate, 0)))
                    key = cutlass.Int64(keys.load((identity, 0)))
                    precedes = other < key or (other == key and candidate < identity)
                else:
                    precedes = before(
                        keys, input_ptr.load(mid), identity, width, packed
                    )
                if precedes:
                    left = mid + 1
                else:
                    right = mid
            output_ptr.store(identity, start + i - own + left - base)


@aot_kernel("preparation_unique_flags")
@variants(OrderSpec(32), OrderSpec(64))
class UniqueFlagsKernel(CuteKernel[OrderSpec]):
    @classmethod
    def default_spec(cls) -> OrderSpec:
        return OrderSpec(32)

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name=f"unique_flags_{self.spec.bits}",
            tensors=(
                SymbolicTensorSpec("keys", "pointer", (), 1, "read"),
                SymbolicTensorSpec("order", "pointer", (), 1, "read"),
                SymbolicTensorSpec("flags", "pointer", (), 1, "write"),
            ),
            enable_tvm_ffi=False,
        )

    def launch_config(self, n: int, width: int = 1) -> LaunchConfig:
        assert n > 0
        return LaunchConfig(
            grid=((n + 127) // 128, 1, 1), block=(128, 1, 1), smem_bytes=0
        )

    @cute.jit
    def launch(
        self,
        keys: Pointer,
        order: Pointer,
        flags: Pointer,
        n: Int32,
        width: Int32,
        key_row: Int64,
        key_col: Int64,
        order_stride: Int64,
        flags_stride: Int64,
        stream: CuteStreamLike,
    ) -> None:
        if n > 0:
            keys_view: GMemRead[U32 | I64] = GMemRead(
                cute.make_tensor(
                    cute.recast_ptr(
                        keys,
                        dtype=cutlass.Int64 if self.spec.bits == 64 else cutlass.Uint32,
                    ),
                    cute.make_layout((n, width), stride=(key_row, key_col)),
                ),
                alignment_bytes=1,
            )
            order_view: GMemRead[I32] = GMemRead(
                cute.make_tensor(
                    cute.recast_ptr(order, dtype=cutlass.Int32),
                    cute.make_layout((n,), stride=(order_stride,)),
                ),
                alignment_bytes=1,
            )
            flags_view: GMemWrite[I32] = GMemWrite(
                cute.make_tensor(
                    cute.recast_ptr(flags, dtype=cutlass.Int32),
                    cute.make_layout((n,), stride=(flags_stride,)),
                ),
                alignment_bytes=1,
            )
            self.kernel(keys_view, order_view, flags_view, n, width).launch(
                grid=(cute.ceil_div(n, 128), 1, 1),
                block=(128, 1, 1),
                smem=0,
                stream=stream,
            )

    @cute.kernel
    def kernel(
        self,
        keys: GMemRead[U32 | I64],
        order: GMemRead[I32],
        flags: GMemWrite[I32],
        n: Int32,
        width: Int32,
    ) -> None:
        i = cute.arch.block_idx()[0] * 128 + cute.arch.thread_idx()[0]
        if i < n:
            flags.store(
                cutlass.Int32(unique_start(keys, order, width, i, order.load(i))), i
            )


@aot_kernel("preparation_unique_publish")
@variants(OrderSpec(32), OrderSpec(64))
class UniquePublishKernel(CuteKernel[OrderSpec]):
    @classmethod
    def default_spec(cls) -> OrderSpec:
        return OrderSpec(32)

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name=f"unique_publish_{self.spec.bits}",
            tensors=(
                SymbolicTensorSpec("keys", "pointer", (), 1, "read"),
                SymbolicTensorSpec("order", "pointer", (), 1, "read"),
                SymbolicTensorSpec("prefix", "pointer", (), 1, "read"),
                SymbolicTensorSpec("representatives", "pointer", (), 1, "write"),
                SymbolicTensorSpec("inverse", "pointer", (), 1, "write"),
                SymbolicTensorSpec("metadata", "pointer", (), 1, "write"),
            ),
            enable_tvm_ffi=False,
        )

    def launch_config(self, n: int, width: int = 1) -> LaunchConfig:
        assert n > 0
        return LaunchConfig(
            grid=((n + 127) // 128, 1, 1), block=(128, 1, 1), smem_bytes=0
        )

    @cute.jit
    def launch(
        self,
        keys: Pointer,
        order: Pointer,
        prefix: Pointer,
        representatives: Pointer,
        inverse: Pointer,
        metadata: Pointer,
        n: Int32,
        width: Int32,
        key_row: Int64,
        key_col: Int64,
        order_stride: Int64,
        prefix_stride: Int64,
        representatives_stride: Int64,
        inverse_stride: Int64,
        metadata_stride: Int64,
        offset: Int32,
        require_pairs: Int32,
        stream: CuteStreamLike,
    ) -> None:
        if n > 0:
            keys_view: GMemRead[U32 | I64] = GMemRead(
                cute.make_tensor(
                    cute.recast_ptr(
                        keys,
                        dtype=cutlass.Int64 if self.spec.bits == 64 else cutlass.Uint32,
                    ),
                    cute.make_layout((n, width), stride=(key_row, key_col)),
                ),
                alignment_bytes=1,
            )
            order_view: GMemRead[I32] = GMemRead(
                cute.make_tensor(
                    cute.recast_ptr(order, dtype=cutlass.Int32),
                    cute.make_layout((n,), stride=(order_stride,)),
                ),
                alignment_bytes=1,
            )
            prefix_view: GMemRead[I32] = GMemRead(
                cute.make_tensor(
                    cute.recast_ptr(prefix, dtype=cutlass.Int32),
                    cute.make_layout((n,), stride=(prefix_stride,)),
                ),
                alignment_bytes=1,
            )
            representatives_view: GMemWrite[I32] = GMemWrite(
                cute.make_tensor(
                    cute.recast_ptr(representatives, dtype=cutlass.Int32),
                    cute.make_layout((n,), stride=(representatives_stride,)),
                ),
                alignment_bytes=1,
            )
            inverse_view: GMemWrite[I32] = GMemWrite(
                cute.make_tensor(
                    cute.recast_ptr(inverse, dtype=cutlass.Int32),
                    cute.make_layout((n,), stride=(inverse_stride,)),
                ),
                alignment_bytes=1,
            )
            metadata_view: GMemWrite[I32] = GMemWrite(
                GroupOutput(
                    self.spec,
                    cute.recast_ptr(metadata, dtype=cutlass.Int32),
                    metadata_stride,
                    offset,
                ),
                alignment_bytes=1,
            )
            self.kernel(
                keys_view,
                order_view,
                prefix_view,
                representatives_view,
                inverse_view,
                metadata_view,
                n,
                width,
                require_pairs,
            ).launch(
                grid=(cute.ceil_div(n, 128), 1, 1),
                block=(128, 1, 1),
                smem=0,
                stream=stream,
            )

    @cute.kernel
    def kernel(
        self,
        keys: GMemRead[U32 | I64],
        order: GMemRead[I32],
        prefix: GMemRead[I32],
        representatives: GMemWrite[I32],
        inverse: GMemWrite[I32],
        metadata: GMemWrite[I32],
        n: Int32,
        width: Int32,
        require_pairs: Int32,
    ) -> None:
        i = cute.arch.block_idx()[0] * 128 + cute.arch.thread_idx()[0]
        if i < n:
            current = order.load(i)
            value = prefix.load(i)
            group = cutlass.Int32(value) - 1
            inverse.store(group, cutlass.Int32(current))
            first = i == 0 or value != prefix.load(max(0, i - 1))
            if first:
                representatives.store(current, group)
            if require_pairs != 0:
                next_same = cutlass.Boolean(i + 1 < n)
                if i + 1 < n:
                    for field in cutlass.range(width):
                        next_same = next_same and keys.load(
                            (current, field)
                        ) == keys.load((order.load(i + 1), field))
                if (not first) == next_same:
                    metadata.store(cutlass.Int32(1), 2)
            if i == n - 1:
                metadata.store(value, 0)


@aot_kernel("preparation_scan_add")
class ScanAddKernel(CuteKernel[ScanSpec]):
    @classmethod
    def default_spec(cls) -> ScanSpec:
        return ScanSpec()

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="scan_add",
            tensors=(
                SymbolicTensorSpec("output_ptr", "pointer", (), 1, "readwrite"),
                SymbolicTensorSpec("totals", "pointer", (), 1, "read"),
            ),
            enable_tvm_ffi=False,
        )

    def launch_config(self, width: int, rows: int = 1) -> LaunchConfig:
        assert rows > 0 and width > 0
        return LaunchConfig(
            grid=((width + 127) // 128, rows, 1), block=(128, 1, 1), smem_bytes=0
        )

    @cute.jit
    def launch(
        self,
        output_ptr: Pointer,
        totals: Pointer,
        rows: Int32,
        width: Int32,
        output_stride: Int64,
        total_stride: Int64,
        stream: CuteStreamLike,
    ) -> None:
        if rows > 0 and width > 0:
            output_ptr_view: GMemReadWrite[I32] = GMemReadWrite(
                cute.make_tensor(
                    cute.recast_ptr(output_ptr, dtype=cutlass.Int32),
                    cute.make_layout((rows * width,), stride=(output_stride,)),
                ),
                alignment_bytes=1,
            )
            totals_view: GMemRead[I32] = GMemRead(
                cute.make_tensor(
                    cute.recast_ptr(totals, dtype=cutlass.Int32),
                    cute.make_layout(
                        (rows * cute.ceil_div(width, 128),), stride=(total_stride,)
                    ),
                ),
                alignment_bytes=1,
            )
            self.kernel(output_ptr_view, totals_view, width).launch(
                grid=(cute.ceil_div(width, 128), rows, 1),
                block=(128, 1, 1),
                smem=0,
                stream=stream,
            )

    @cute.kernel
    def kernel(
        self, output_ptr: GMemReadWrite[I32], totals: GMemRead[I32], width: Int32
    ) -> None:
        block, row, _ = cute.arch.block_idx()
        column = block * 128 + cute.arch.thread_idx()[0]
        if column < width and block > 0:
            index = row * width + column
            output_ptr.store(
                output_ptr.load(index)
                + totals.load(row * cute.ceil_div(width, 128) + block - 1),
                index,
            )


@aot_kernel("preparation_scan_copy_level")
class ScanCopyLevelKernel(CuteKernel[ScanSpec]):
    @classmethod
    def default_spec(cls) -> ScanSpec:
        return ScanSpec()

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="scan_copy_level",
            tensors=(
                SymbolicTensorSpec("input_ptr", "pointer", (), 1, "read"),
                SymbolicTensorSpec("output_ptr", "pointer", (), 1, "write"),
                SymbolicTensorSpec("totals", "pointer", (), 1, "write"),
            ),
            enable_tvm_ffi=False,
        )

    def launch_config(self, width: int, rows: int = 1) -> LaunchConfig:
        assert rows > 0 and width > 0
        return LaunchConfig(
            grid=((width + 127) // 128, rows, 1), block=(128, 1, 1), smem_bytes=0
        )

    @cute.jit
    def launch(
        self,
        input_ptr: Pointer,
        output_ptr: Pointer,
        totals: Pointer,
        rows: Int32,
        width: Int32,
        input_stride: Int64,
        output_stride: Int64,
        total_stride: Int64,
        stream: CuteStreamLike,
    ) -> None:
        if rows > 0 and width > 0:
            input_ptr_view: GMemRead[I32] = GMemRead(
                cute.make_tensor(
                    cute.recast_ptr(input_ptr, dtype=cutlass.Int32),
                    cute.make_layout((rows * width,), stride=(input_stride,)),
                ),
                alignment_bytes=1,
            )
            output_ptr_view: GMemWrite[I32] = GMemWrite(
                cute.make_tensor(
                    cute.recast_ptr(output_ptr, dtype=cutlass.Int32),
                    cute.make_layout((rows * width,), stride=(output_stride,)),
                ),
                alignment_bytes=1,
            )
            totals_view: GMemWrite[I32] = GMemWrite(
                cute.make_tensor(
                    cute.recast_ptr(totals, dtype=cutlass.Int32),
                    cute.make_layout(
                        (rows * cute.ceil_div(width, 128),), stride=(total_stride,)
                    ),
                ),
                alignment_bytes=1,
            )
            self.kernel(input_ptr_view, output_ptr_view, totals_view, width).launch(
                grid=(cute.ceil_div(width, 128), rows, 1),
                block=(128, 1, 1),
                smem=0,
                stream=stream,
            )

    @cute.kernel
    def kernel(
        self,
        input_ptr: GMemRead[I32],
        output_ptr: GMemWrite[I32],
        totals: GMemWrite[I32],
        width: Int32,
    ) -> None:
        block, row, _ = cute.arch.block_idx()
        lane = cute.arch.thread_idx()[0]
        column = block * 128 + lane
        index = row * width + column
        value = cutlass.Int32(0)
        if column < width:
            value = input_ptr.load(index)
        value = scan_prefix(value, lane)
        if column < width:
            output_ptr.store(value, index)
        if lane == 127:
            totals.store(value, row * cute.ceil_div(width, 128) + block)


@aot_kernel("preparation_scan_inplace_level")
class ScanInplaceLevelKernel(CuteKernel[ScanSpec]):
    @classmethod
    def default_spec(cls) -> ScanSpec:
        return ScanSpec()

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="scan_inplace_level",
            tensors=(
                SymbolicTensorSpec("output_ptr", "pointer", (), 1, "readwrite"),
                SymbolicTensorSpec("totals", "pointer", (), 1, "write"),
            ),
            enable_tvm_ffi=False,
        )

    def launch_config(self, width: int, rows: int = 1) -> LaunchConfig:
        assert rows > 0 and width > 0
        return LaunchConfig(
            grid=((width + 127) // 128, rows, 1), block=(128, 1, 1), smem_bytes=0
        )

    @cute.jit
    def launch(
        self,
        output_ptr: Pointer,
        totals: Pointer,
        rows: Int32,
        width: Int32,
        output_stride: Int64,
        total_stride: Int64,
        stream: CuteStreamLike,
    ) -> None:
        if rows > 0 and width > 0:
            output_ptr_view: GMemReadWrite[I32] = GMemReadWrite(
                cute.make_tensor(
                    cute.recast_ptr(output_ptr, dtype=cutlass.Int32),
                    cute.make_layout((rows * width,), stride=(output_stride,)),
                ),
                alignment_bytes=1,
            )
            totals_view: GMemWrite[I32] = GMemWrite(
                cute.make_tensor(
                    cute.recast_ptr(totals, dtype=cutlass.Int32),
                    cute.make_layout(
                        (rows * cute.ceil_div(width, 128),), stride=(total_stride,)
                    ),
                ),
                alignment_bytes=1,
            )
            self.kernel(output_ptr_view, totals_view, width).launch(
                grid=(cute.ceil_div(width, 128), rows, 1),
                block=(128, 1, 1),
                smem=0,
                stream=stream,
            )

    @cute.kernel
    def kernel(
        self, output_ptr: GMemReadWrite[I32], totals: GMemWrite[I32], width: Int32
    ) -> None:
        block, row, _ = cute.arch.block_idx()
        lane = cute.arch.thread_idx()[0]
        column = block * 128 + lane
        index = row * width + column
        value = cutlass.Int32(0)
        if column < width:
            value = output_ptr.load(index)
        value = scan_prefix(value, lane)
        if column < width:
            output_ptr.store(value, index)
        if lane == 127:
            totals.store(value, row * cute.ceil_div(width, 128) + block)


@aot_kernel("preparation_scan_copy_single")
class ScanCopySingleKernel(CuteKernel[ScanSpec]):
    @classmethod
    def default_spec(cls) -> ScanSpec:
        return ScanSpec()

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="scan_copy_single",
            tensors=(
                SymbolicTensorSpec("input_ptr", "pointer", (), 1, "read"),
                SymbolicTensorSpec("output_ptr", "pointer", (), 1, "write"),
            ),
            enable_tvm_ffi=False,
        )

    def launch_config(self, width: int, rows: int = 1) -> LaunchConfig:
        assert rows > 0 and width > 0
        return LaunchConfig(
            grid=((width + 127) // 128, rows, 1), block=(128, 1, 1), smem_bytes=0
        )

    @cute.jit
    def launch(
        self,
        input_ptr: Pointer,
        output_ptr: Pointer,
        rows: Int32,
        width: Int32,
        input_stride: Int64,
        output_stride: Int64,
        stream: CuteStreamLike,
    ) -> None:
        if rows > 0 and width > 0:
            input_ptr_view: GMemRead[I32] = GMemRead(
                cute.make_tensor(
                    cute.recast_ptr(input_ptr, dtype=cutlass.Int32),
                    cute.make_layout((rows * width,), stride=(input_stride,)),
                ),
                alignment_bytes=1,
            )
            output_ptr_view: GMemWrite[I32] = GMemWrite(
                cute.make_tensor(
                    cute.recast_ptr(output_ptr, dtype=cutlass.Int32),
                    cute.make_layout((rows * width,), stride=(output_stride,)),
                ),
                alignment_bytes=1,
            )
            self.kernel(input_ptr_view, output_ptr_view, width).launch(
                grid=(cute.ceil_div(width, 128), rows, 1),
                block=(128, 1, 1),
                smem=0,
                stream=stream,
            )

    @cute.kernel
    def kernel(
        self, input_ptr: GMemRead[I32], output_ptr: GMemWrite[I32], width: Int32
    ) -> None:
        block, row, _ = cute.arch.block_idx()
        lane = cute.arch.thread_idx()[0]
        column = block * 128 + lane
        index = row * width + column
        value = cutlass.Int32(0)
        if column < width:
            value = input_ptr.load(index)
        value = scan_prefix(value, lane)
        if column < width:
            output_ptr.store(value, index)


@aot_kernel("preparation_scan_inplace_single")
class ScanInplaceSingleKernel(CuteKernel[ScanSpec]):
    @classmethod
    def default_spec(cls) -> ScanSpec:
        return ScanSpec()

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="scan_inplace_single",
            tensors=(SymbolicTensorSpec("output_ptr", "pointer", (), 1, "readwrite"),),
            enable_tvm_ffi=False,
        )

    def launch_config(self, width: int, rows: int = 1) -> LaunchConfig:
        assert rows > 0 and width > 0
        return LaunchConfig(
            grid=((width + 127) // 128, rows, 1), block=(128, 1, 1), smem_bytes=0
        )

    @cute.jit
    def launch(
        self,
        output_ptr: Pointer,
        rows: Int32,
        width: Int32,
        output_stride: Int64,
        stream: CuteStreamLike,
    ) -> None:
        if rows > 0 and width > 0:
            output_ptr_view: GMemReadWrite[I32] = GMemReadWrite(
                cute.make_tensor(
                    cute.recast_ptr(output_ptr, dtype=cutlass.Int32),
                    cute.make_layout((rows * width,), stride=(output_stride,)),
                ),
                alignment_bytes=1,
            )
            self.kernel(output_ptr_view, width).launch(
                grid=(cute.ceil_div(width, 128), rows, 1),
                block=(128, 1, 1),
                smem=0,
                stream=stream,
            )

    @cute.kernel
    def kernel(self, output_ptr: GMemReadWrite[I32], width: Int32) -> None:
        block, row, _ = cute.arch.block_idx()
        lane = cute.arch.thread_idx()[0]
        column = block * 128 + lane
        index = row * width + column
        value = cutlass.Int32(0)
        if column < width:
            value = output_ptr.load(index)
        value = scan_prefix(value, lane)
        if column < width:
            output_ptr.store(value, index)
