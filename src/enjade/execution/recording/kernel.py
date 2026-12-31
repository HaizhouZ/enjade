"""Gather frame-time samples from a borrowed, possibly strided field."""

from __future__ import annotations

from kCuteDSL.aot import AotSpec, SymbolicTensorSpec, SymDim, aot_kernel, variants
from kCuteDSL.core import CuteKernel, GMemRead, GMemWrite, LaunchConfig
from kCuteDSL.dsl import cute, cutlass
from kCuteDSL.types import F32, F64, I32, CuteStreamLike, CuteTensorLike, IndexLike

from enjade.execution.recording.spec import RecordingSpec


@aot_kernel("record_samples")
@variants(RecordingSpec(), RecordingSpec("float64"))
class RecordingKernel(CuteKernel[RecordingSpec]):
    @classmethod
    def default_spec(cls) -> RecordingSpec:
        return RecordingSpec()

    def aot_signature(self) -> AotSpec:
        n, xyz = SymDim("N"), SymDim("XYZ")
        return AotSpec(
            name="record_" + self.spec.dtype,
            tensors=(
                SymbolicTensorSpec(
                    "source",
                    self.spec.dtype,
                    (n, xyz),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "clock",
                    "int32",
                    (SymDim("S"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "target",
                    "float32",
                    (SymDim("T"), n, xyz),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
            ),
            enable_tvm_ffi=False,
        )

    def launch_config(self, n: int) -> LaunchConfig:
        assert n > 0
        t = self.spec.threads
        return LaunchConfig(grid=((n + t - 1) // t, 1, 1), block=(t, 1, 1))

    @cute.jit
    def launch(
        self,
        source: CuteTensorLike,
        clock: CuteTensorLike,
        target: CuteTensorLike,
        stream: CuteStreamLike,
    ) -> None:
        values: GMemRead[F32 | F64] = GMemRead(source, alignment_bytes=4)
        state: GMemRead[I32] = GMemRead(clock, alignment_bytes=4)
        frames: GMemWrite[F32] = GMemWrite(target, alignment_bytes=4)
        n = source.shape[0]
        t = self.spec.threads
        if n > 0:
            self.kernel(values, state, frames, n, target.shape[0]).launch(
                grid=((n + t - 1) // t, 1, 1), block=(t, 1, 1), stream=stream
            )

    @cute.kernel
    def kernel(
        self,
        values: GMemRead[F32 | F64],
        state: GMemRead[I32],
        frames: GMemWrite[F32],
        n: IndexLike,
        capacity: IndexLike,
    ) -> None:
        row = cute.arch.block_idx()[0] * self.spec.threads + cute.arch.thread_idx()[0]
        frame = state.load(1) + 1
        if row < n and frame < capacity and state.load(2) == 0:
            for j in cutlass.range_constexpr(3):
                frames.store(cutlass.Float32(values.load((row, j))), (frame, row, j))
