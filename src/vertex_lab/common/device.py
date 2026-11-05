# ruff: noqa: E741
"""Compile-time launch patterns and warp-aggregated integer reservations."""

import tilelang.language as T


@T.macro
def warp_increment(counter, index, result):
    mask = T.uint32(T.activemask())
    group = T.match_any_sync(index, mask=mask)
    leader = T.__ffs(group) - 1
    lane = T.get_thread_binding() % 32
    base = T.alloc_var("int32", init=0)
    if lane == leader:
        base = T.atomic_add(
            counter[index], T.int32(T.popcount(group)), return_prev=True
        )
    start = T.shfl_sync(base, leader, mask=group)
    before = group & ((T.uint32(1) << T.uint32(lane)) - T.uint32(1))
    result[0] = start + T.int32(T.popcount(before))


@T.macro
def key_lower_bound(keys, order, low, high):
    begin = T.alloc_var("int32", init=0)
    end = T.alloc_var("int32", init=order.shape[0])
    while begin < end:
        middle = (begin + end) // 2
        row = order[middle]
        before = keys[row, 0] < low or (keys[row, 0] == low and keys[row, 1] < high)
        if before:
            begin = middle + 1
        else:
            end = middle
    return begin
