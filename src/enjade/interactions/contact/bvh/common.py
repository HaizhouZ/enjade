"""Stable median BVH topology and immutable query scheduling on device."""

from __future__ import annotations

from kCuteDSL.core import (
    GMemRead,
    GMemReadWrite,
    common_kernel,
)
from kCuteDSL.dsl import cute, cutlass
from kCuteDSL.types import F32, I32, CuteTensorLike, IndexLike

from enjade.interactions.contact.bvh.spec import TreeSpec
from enjade.interactions.contact.bvh.workspace import BoundsWorkspace


@common_kernel
@cute.jit
def bounds(
    points: GMemRead[F32],
    indices: GMemRead[I32] | GMemReadWrite[I32],
    first: IndexLike,
    count: IndexLike,
) -> tuple[CuteTensorLike, CuteTensorLike]:
    """Reduce one indexed point range per 128-thread block."""
    low = cute.make_rmem_tensor(cute.make_layout((3,)), cutlass.Float32)
    high = cute.make_rmem_tensor(cute.make_layout((3,)), cutlass.Float32)
    scratch = cutlass.utils.SmemAllocator().allocate_tensor(
        cutlass.Float32, cute.make_ordered_layout((6, 64), order=(1, 0)), 4
    )
    lane = cute.arch.thread_idx()[0]
    for k in cutlass.range_constexpr(3):
        lower = cutlass.Float32(float("inf"))
        upper = -lower
        for i in cutlass.range(lane, count, 128):
            value = points.load((indices.load(first + i), k))
            lower, upper = min(lower, value), max(upper, value)
        low[k], high[k] = lower, upper
    # Each stage reads the upper half from its own lane range. Successive
    # producers must wait until all previous readers have finished.
    with BoundsWorkspace(TreeSpec(), scratch) as workspace:
        for step in cutlass.range_constexpr(7):
            stride = 64 >> step
            with workspace.produce_stage() as dst:
                if lane >= stride and lane < 2 * stride:
                    for k in cutlass.range_constexpr(3):
                        dst.store(low[k], (k, lane - stride))
                        dst.store(high[k], (k + 3, lane - stride))
            cute.arch.sync_threads()
            with workspace.consume_stage() as src:
                if lane < stride:
                    for k in cutlass.range_constexpr(3):
                        low[k] = min(low[k], src.as_read_view().load((k, lane)))
                        high[k] = max(high[k], src.as_read_view().load((k + 3, lane)))
            cute.arch.sync_threads()
    return low, high
