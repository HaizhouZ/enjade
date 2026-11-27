# ruff: noqa: E741
"""Compile-time launch patterns and warp-aggregated integer reservations."""
import cutlass
from cutlass import cute


@cute.jit
def warp_increment(counter, index, result):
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
    result[0] = start + cutlass.Int32(cute.arch.popc(before))


@cute.jit
def key_lower_bound(keys, order, low, high):
    begin = cutlass.Int32(0)
    end = cutlass.Int32(order.shape[0])
    while begin < end:
        middle = (begin + end) // 2
        row = order[middle]
        before = keys[row, 0] < low or (keys[row, 0] == low and keys[row, 1] < high)
        if before:
            begin = middle + 1
        else:
            end = middle
    return begin
