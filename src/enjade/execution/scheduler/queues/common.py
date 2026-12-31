"""Maximum displacement on the active solver lanes."""

from cutlass.cute import Float32, Int32
from kCuteDSL.core import GMemRead, common_kernel
from kCuteDSL.dsl import cute, cutlass
from kCuteDSL.types import F32

from enjade.execution.scheduler.queues.spec import ConvergenceSpec
from enjade.execution.scheduler.queues.workspace import PeakWorkspace


@common_kernel
@cute.jit
def max_abs(
    values: GMemRead[F32], n: Int32, start: Int32, stride: int | Int32
) -> Float32:
    peak = cutlass.Float32(0)
    for i in cutlass.range(start, n, stride):
        x = abs(values.load(i))
        peak = max(peak, x) if cute.math.isfinite(x) else cutlass.Float32(float("inf"))
    return peak


@common_kernel
@cute.jit
def block_max(value: Float32) -> Float32:
    tid = cute.arch.thread_idx()[0]
    scratch = cutlass.utils.SmemAllocator().allocate_tensor(
        cutlass.Float32, cute.make_layout((8,)), 4
    )
    with PeakWorkspace(ConvergenceSpec(), scratch) as workspace:
        for j in cutlass.range_constexpr(5):
            value = max(value, cute.arch.shuffle_sync_down(value, 16 >> j))
        with workspace.produce_stage() as dst:
            if tid % 32 == 0:
                dst.store(value, tid // 32)
        cute.arch.sync_threads()
        with workspace.consume_stage() as src:
            if tid < 32:
                value = src.as_read_view().load(tid) if tid < 8 else cutlass.Float32(0)
                for j in cutlass.range_constexpr(5):
                    value = max(value, cute.arch.shuffle_sync_down(value, 16 >> j))
    return value
