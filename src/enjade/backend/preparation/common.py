"""Stable indirect order and inclusive prefix primitives for preparation operators."""

from cutlass.base_dsl.typing import Constexpr
from cutlass.cute import Boolean, Int32, Integer
from kCuteDSL.core import GMemRead, GMemReadWrite, SMemReadView, common_kernel
from kCuteDSL.dsl import cute, cutlass
from kCuteDSL.types import I32, I64, U32, CuteTensorLike

from enjade.backend.preparation.spec import ScanSpec
from enjade.backend.preparation.workspace import SumWorkspace


@common_kernel
@cute.jit
def before(
    Keys: GMemRead[U32 | I64] | GMemReadWrite[U32] | SMemReadView[U32 | I64],
    a: int | Integer,
    b: int | Integer,
    width: int | Integer,
    packed: Constexpr[bool],
) -> bool | Boolean:
    less = cutlass.Boolean(False)
    equal = cutlass.Boolean(True)
    for field in range(width):
        if cutlass.const_expr(not packed):
            left = cutlass.Uint64(cutlass.Uint32(Keys.load((a, field))))
            right = cutlass.Uint64(cutlass.Uint32(Keys.load((b, field))))
            less = less or (equal and left < right)
            equal = equal and left == right
        else:
            less = less or (equal and Keys.load((a, field)) < Keys.load((b, field)))
            equal = equal and Keys.load((a, field)) == Keys.load((b, field))
    return less or (equal and a < b)


@common_kernel
@cute.jit
def block_sort(
    Keys: GMemRead[U32 | I64] | GMemReadWrite[U32] | SMemReadView[U32 | I64],
    Indices: CuteTensorLike,
    count: int | Integer,
    width: int | Integer,
    packed: Constexpr[bool],
) -> None:
    lane = cute.arch.thread_idx()[0]
    for stage in range(7):
        for step in range(stage + 1):
            other = lane ^ (1 << (stage - step))
            if lane < other:
                a, b = cutlass.Int32(Indices[lane]), cutlass.Int32(Indices[other])
                less = cutlass.Boolean(False)
                if a < count:
                    if b < count:
                        less = before(Keys, a, b, width, packed)
                    else:
                        less = True
                ascending = (lane & (1 << (stage + 1))) == 0
                if (ascending and not less) or (not ascending and less):
                    Indices[lane], Indices[other] = b, a
            cute.arch.sync_threads()


@common_kernel
@cute.jit
def unique_start(
    keys: GMemRead[U32 | I64],
    order: GMemRead[I32],
    width: int | Integer,
    i: int | Integer,
    current: int | Integer,
) -> bool | Boolean:
    first = cutlass.Boolean(i == 0)
    if i > 0:
        previous = order.load(i - 1)
        for field in range(width):
            first = first or keys.load((current, field)) != keys.load((previous, field))
    return first


@common_kernel
@cute.jit
def scan_prefix(value: Int32, lane: int | Integer) -> Int32:
    for level in cutlass.range_constexpr(5):
        prior = cute.arch.shuffle_sync_up(value, 1 << level, mask_and_clamp=0)
        if lane % 32 >= 1 << level:
            value += prior
    sums = cute.make_tensor(
        cute.arch.alloc_smem(cutlass.Int32, 4), cute.make_layout((4,))
    )
    with SumWorkspace(ScanSpec(), sums) as workspace:
        with workspace.produce_stage() as write:
            if lane % 32 == 31:
                write.store(value, lane // 32)
        cute.arch.sync_threads()
        with workspace.consume_stage() as read:
            for warp in cutlass.range_constexpr(4):
                if warp < lane // 32:
                    value += read.as_read_view().load(warp)
    return value
