"""CUDA graph loop predicates, frame accounting and status propagation."""

from __future__ import annotations

from cutlass.cute import Int32, Int64, Pointer
from kCuteDSL.aot import AotSpec, SymbolicTensorSpec, aot_kernel
from kCuteDSL.core import CuteKernel, GMemRead, GMemReadWrite, LaunchConfig
from kCuteDSL.dsl import cute, cutlass
from kCuteDSL.types import I32, CuteStreamLike

from enjade.backend.aot.backend.common import set_conditional
from enjade.execution.loop_control.components import FrameStatus
from enjade.execution.loop_control.spec import ControlSpec, LatchSpec


@aot_kernel("loop_row_gate")
class RowGateKernel(CuteKernel[ControlSpec]):
    @classmethod
    def default_spec(cls) -> ControlSpec:
        return ControlSpec()

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="run_row_gate",
            tensors=(
                SymbolicTensorSpec("status", "pointer", (), 4, "read"),
                SymbolicTensorSpec("other", "pointer", (), 4, "read"),
            ),
            enable_tvm_ffi=False,
        )

    def launch_config(self) -> LaunchConfig:
        return LaunchConfig(grid=(1, 1, 1), block=(self.spec.threads, 1, 1))

    @cute.jit
    def launch(
        self,
        status: Pointer,
        other: Pointer,
        width: Int32,
        last: Int32,
        handle: Int64,
        stream: CuteStreamLike,
    ) -> None:
        status_view: GMemRead[I32] = GMemRead(
            cute.make_tensor(
                cute.recast_ptr(status, dtype=cutlass.Int32), cute.make_layout((1,))
            ),
            alignment_bytes=4,
        )
        other_view: GMemRead[I32] = GMemRead(
            cute.make_tensor(
                cute.recast_ptr(other, dtype=cutlass.Int32), cute.make_layout((1,))
            ),
            alignment_bytes=4,
        )
        self.kernel(status_view, other_view, width, last, handle).launch(
            grid=(1, 1, 1), block=(self.spec.threads, 1, 1), stream=stream
        )

    @cute.kernel
    def kernel(
        self,
        status: GMemRead[I32],
        other: GMemRead[I32],
        width: Int32,
        last: Int32,
        handle: Int64,
    ) -> None:
        rows = max(status.load(0), other.load(0))
        index = cutlass.Int32(0)
        for level in cutlass.range_constexpr(9):
            if rows > width << level:
                index = level + 1
        set_conditional(cutlass.Uint64(handle), cutlass.Uint32(min(index, last)))


@aot_kernel("loop_begin")
class BeginKernel(CuteKernel[ControlSpec]):
    @classmethod
    def default_spec(cls) -> ControlSpec:
        return ControlSpec()

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="run_begin",
            tensors=(
                SymbolicTensorSpec("state", "pointer", (), 4, "readwrite"),
                SymbolicTensorSpec("request", "pointer", (), 4, "read"),
            ),
            enable_tvm_ffi=False,
        )

    def launch_config(self) -> LaunchConfig:
        return LaunchConfig(grid=(1, 1, 1), block=(self.spec.threads, 1, 1))

    @cute.jit
    def launch(
        self,
        state: Pointer,
        request: Pointer,
        state_stride: Int64,
        request_stride: Int64,
        handle: Int64,
        capacity: Int32,
        stream: CuteStreamLike,
    ) -> None:
        state_view: GMemReadWrite[I32] = GMemReadWrite(
            cute.make_tensor(
                cute.recast_ptr(state, dtype=cutlass.Int32),
                cute.make_layout((4,), stride=(state_stride,)),
            ),
            alignment_bytes=4,
        )
        request_view: GMemRead[I32] = GMemRead(
            cute.make_tensor(
                cute.recast_ptr(request, dtype=cutlass.Int32),
                cute.make_layout((1,), stride=(request_stride,)),
            ),
            alignment_bytes=4,
        )
        self.kernel(state_view, request_view, handle, capacity).launch(
            grid=(1, 1, 1), block=(self.spec.threads, 1, 1), stream=stream
        )

    @cute.kernel
    def kernel(
        self,
        state: GMemReadWrite[I32],
        request: GMemRead[I32],
        handle: Int64,
        capacity: Int32,
    ) -> None:
        if cute.arch.thread_idx()[0] == 0:
            state.store(cutlass.Int32(request.load(0)), 0)
            if cutlass.Int32(state.load(0)) < 0 or (
                capacity > 0
                and cutlass.Int32(state.load(0))
                > capacity - cutlass.Int32(state.load(1))
            ):
                state.store(cutlass.Int32(state.load(2)) | 64, 2)
                if cutlass.Int32(state.load(3)) == 0:
                    state.store(cutlass.Int32(state.load(1)) + 1, 3)
            active = cutlass.Uint32(
                cutlass.Int32(state.load(0)) > 0 and cutlass.Int32(state.load(2)) == 0
            )
            set_conditional(cutlass.Uint64(handle), active)


@aot_kernel("loop_finish")
class FinishKernel(CuteKernel[ControlSpec]):
    @classmethod
    def default_spec(cls) -> ControlSpec:
        return ControlSpec()

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="run_finish",
            tensors=(SymbolicTensorSpec("state", "pointer", (), 4, "readwrite"),),
            enable_tvm_ffi=False,
        )

    def launch_config(self) -> LaunchConfig:
        return LaunchConfig(grid=(1, 1, 1), block=(self.spec.threads, 1, 1))

    @cute.jit
    def launch(
        self, state: Pointer, state_stride: Int64, handle: Int64, stream: CuteStreamLike
    ) -> None:
        state_view: GMemReadWrite[I32] = GMemReadWrite(
            cute.make_tensor(
                cute.recast_ptr(state, dtype=cutlass.Int32),
                cute.make_layout((4,), stride=(state_stride,)),
            ),
            alignment_bytes=4,
        )
        self.kernel(state_view, handle).launch(
            grid=(1, 1, 1), block=(self.spec.threads, 1, 1), stream=stream
        )

    @cute.kernel
    def kernel(self, state: GMemReadWrite[I32], handle: Int64) -> None:
        if cute.arch.thread_idx()[0] == 0:
            state.store(cutlass.Int32(state.load(0)) - 1, 0)
            if cutlass.Int32(state.load(2)) == 0:
                state.store(cutlass.Int32(state.load(1)) + 1, 1)
            active = cutlass.Uint32(
                cutlass.Int32(state.load(0)) > 0 and cutlass.Int32(state.load(2)) == 0
            )
            set_conditional(cutlass.Uint64(handle), active)


@aot_kernel("loop_fixed_sweeps")
class FixedSweepsKernel(CuteKernel[ControlSpec]):
    @classmethod
    def default_spec(cls) -> ControlSpec:
        return ControlSpec()

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="run_fixed_sweeps",
            tensors=(SymbolicTensorSpec("counter", "pointer", (), 4, "readwrite"),),
            enable_tvm_ffi=False,
        )

    def launch_config(self) -> LaunchConfig:
        return LaunchConfig(grid=(1, 1, 1), block=(self.spec.threads, 1, 1))

    @cute.jit
    def launch(
        self,
        counter: Pointer,
        count: Int32,
        handle: Int64,
        next_prepare: Int64,
        stream: CuteStreamLike,
    ) -> None:
        counter_view: GMemReadWrite[I32] = GMemReadWrite(
            cute.make_tensor(
                cute.recast_ptr(counter, dtype=cutlass.Int32), cute.make_layout((1,))
            ),
            alignment_bytes=4,
        )
        self.kernel(counter_view, count, handle, next_prepare).launch(
            grid=(1, 1, 1), block=(self.spec.threads, 1, 1), stream=stream
        )

    @cute.kernel
    def kernel(
        self,
        counter: GMemReadWrite[I32],
        count: Int32,
        handle: Int64,
        next_prepare: Int64,
    ) -> None:
        remaining = count
        if count == 0:
            remaining = cutlass.Int32(counter.load(0)) - 1
        counter.store(remaining, 0)
        active = cutlass.Uint32(remaining > 0)
        set_conditional(cutlass.Uint64(handle), active)
        if next_prepare != 0:
            set_conditional(cutlass.Uint64(next_prepare), active)


@aot_kernel("loop_latch")
class LatchKernel(CuteKernel[LatchSpec]):
    @classmethod
    def default_spec(cls) -> LatchSpec:
        return LatchSpec()

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="run_latch",
            tensors=(
                SymbolicTensorSpec("state", "pointer", (), 4, "readwrite"),
                SymbolicTensorSpec("counts", "pointer", (), 4, "read"),
            ),
            enable_tvm_ffi=False,
        )

    def launch_config(self) -> LaunchConfig:
        return LaunchConfig(grid=(1, 1, 1), block=(self.spec.threads, 1, 1))

    @cute.jit
    def launch(
        self,
        state: Pointer,
        counts: Pointer,
        worlds: Int32,
        columns: Int32,
        state_stride: Int64,
        count_row: Int64,
        count_col: Int64,
        stream: CuteStreamLike,
    ) -> None:
        if worlds > 0:
            state_view: GMemReadWrite[I32] = GMemReadWrite(
                FrameStatus(
                    self.spec, cute.recast_ptr(state, dtype=cutlass.Int32), state_stride
                ),
                alignment_bytes=4,
            )
            counts_view: GMemRead[I32] = GMemRead(
                cute.make_tensor(
                    cute.recast_ptr(counts, dtype=cutlass.Int32),
                    cute.make_layout((worlds, columns), stride=(count_row, count_col)),
                ),
                alignment_bytes=4,
            )
            self.kernel(state_view, counts_view, worlds).launch(
                grid=(1, 1, 1), block=(self.spec.threads, 1, 1), stream=stream
            )

    @cute.kernel
    def kernel(
        self, state: GMemReadWrite[I32], counts: GMemRead[I32], worlds: Int32
    ) -> None:
        for w in cutlass.range(
            cute.arch.thread_idx()[0], worlds, cute.arch.block_dim()[0]
        ):
            if cutlass.Int32(counts.load((w, 2))) != 0:
                state.store(cutlass.Int32(counts.load((w, 2))), 2)
                state.store(cutlass.Int32(state.load(1)) + 1, 3)
