"""Save or restore disjoint state spans addressed by a resident descriptor table."""

from __future__ import annotations

from kCuteDSL.aot import AotSpec, SymbolicTensorSpec, SymDim, aot_kernel, variants
from kCuteDSL.core import CuteKernel, GMemRead, LaunchConfig
from kCuteDSL.dsl import cute, cutlass
from kCuteDSL.types import I32, I64, U8, CuteStreamLike, CuteTensorLike, IndexLike

from enjade.execution.segments.spec import SegmentSpec


@aot_kernel("state_segments")
@variants(SegmentSpec(), SegmentSpec(byte_mask=True), SegmentSpec(save=True))
class SegmentKernel(CuteKernel[SegmentSpec]):
    @classmethod
    def default_spec(cls) -> SegmentSpec:
        return SegmentSpec()

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="save"
            if self.spec.save
            else "restore_bytes"
            if self.spec.byte_mask
            else "restore",
            tensors=(
                SymbolicTensorSpec(
                    "table",
                    "int64",
                    (SymDim("Words"),),
                    8,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "mask",
                    "uint8" if self.spec.byte_mask else "int32",
                    (SymDim("Worlds"),),
                    1 if self.spec.byte_mask else 4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
            ),
            enable_tvm_ffi=False,
        )

    def launch_config(self, n: int) -> LaunchConfig:
        assert n > 0
        return LaunchConfig(grid=(n, 1, 1), block=(self.spec.threads, 1, 1))

    @cute.jit
    def launch(
        self,
        table: CuteTensorLike,
        mask: CuteTensorLike,
        count: IndexLike,
        workers: IndexLike,
        stream: CuteStreamLike,
    ) -> None:
        rows: GMemRead[I64] = GMemRead(table, alignment_bytes=8)
        selected: GMemRead[U8 | I32] = GMemRead(
            mask, alignment_bytes=1 if self.spec.byte_mask else 4
        )
        self.kernel(rows, selected, count, workers).launch(
            grid=(workers, 1, 1), block=(self.spec.threads, 1, 1), stream=stream
        )

    @cute.kernel
    def kernel(
        self,
        table: GMemRead[I64],
        mask: GMemRead[U8 | I32],
        count: IndexLike,
        workers: IndexLike,
    ) -> None:
        for row in cutlass.range(cute.arch.block_idx()[0], count, workers):
            base = 7 * row
            selected = cutlass.Boolean(True)
            if cutlass.const_expr(not self.spec.save):
                selected = mask.load(cutlass.Int32(table.load(base + 3))) != 0
            if selected:
                n = table.load(base + 2)
                step = table.load(base + 6)
                dst = cute.make_tensor(
                    cute.make_ptr(cutlass.Uint32, table.load(base)), cute.make_layout(n)
                )
                src = cute.make_tensor(
                    cute.make_ptr(cutlass.Uint32, table.load(base + 1)),
                    cute.make_layout(n),
                )
                i = cutlass.Int64(cute.arch.thread_idx()[0])
                while i < n:
                    if cutlass.const_expr(self.spec.save):
                        src[i] = dst[i * step]
                    else:
                        if table.load(base + 1) != 0:
                            dst[i * step] = src[i]
                        else:
                            dst[i * step] = cutlass.Uint32(
                                table.load(base + 4) + i * table.load(base + 5)
                            )
                    i += self.spec.threads
