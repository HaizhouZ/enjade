"""Compile-time launch patterns and warp-aggregated integer reservations."""

from cutlass._mlir.dialects import nvvm
from cutlass.cute import Boolean, Integer
from kCuteDSL.core import GMemRead, common_kernel
from kCuteDSL.dsl import cute, cutlass
from kCuteDSL.types import I32, U32, IndexLike

from enjade.backend.device.spec import Addressable, PredicateReduction


@common_kernel
@cute.jit
def warp_increment(counter: Addressable, index: int | Integer) -> Integer:
    mask = cute.arch.activemask()
    group = cute.arch.match_sync(mask, cutlass.Int32(index), kind="any")
    leader = 31 - cute.arch.clz(group & (cutlass.Uint32(0) - group))
    lane = cute.arch.thread_idx()[0] % 32
    base = cutlass.Int32(0)
    if lane == leader:
        base = cute.arch.atomic_add(
            counter.iterator + cute.crd2idx(index, counter.layout),
            cutlass.Int32(cute.arch.popc(group)),
        )
    start = cute.arch.shuffle_sync(base, leader, mask=group)
    before = group & ((cutlass.Uint32(1) << cutlass.Uint32(lane)) - cutlass.Uint32(1))
    return start + cutlass.Int32(cute.arch.popc(before))


@common_kernel
@cute.jit
def key_lower_bound(
    keys: GMemRead[U32],
    order: GMemRead[I32],
    count: IndexLike,
    low: IndexLike,
    high: IndexLike,
) -> IndexLike:
    begin = cutlass.Int32(0)
    end = cutlass.Int32(count)
    while begin < end:
        middle = (begin + end) // 2
        row = order.load(middle)
        before = keys.load((row, 0)) < low or (
            keys.load((row, 0)) == low and keys.load((row, 1)) < high
        )
        if before:
            begin = middle + 1
        else:
            end = middle
    return begin


@cute.extern(name="vertex_grid_sync", overloaded=False)
def grid_sync() -> None:
    """Cooperative barrier. The native compiler links the device bitcode."""


@common_kernel
@cute.jit
def reduction_result(operation: PredicateReduction) -> Boolean:
    return cutlass.Boolean(operation.res)


@common_kernel
@cute.jit
def block_any(predicate: bool | Boolean) -> Boolean:
    """Perform a block-wide logical OR, including its CTA barrier."""
    return reduction_result(
        nvvm.BarrierCTAReduxOp(
            cutlass.Boolean(predicate).ir_value(),
            cutlass.Int32(0).ir_value(),
            nvvm.BarrierReduxKind.OR,
            aligned=True,
        )
    )
