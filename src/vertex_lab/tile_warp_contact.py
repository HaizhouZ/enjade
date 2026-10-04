"""Warp aggregation of contact counter reservations (SM80+)."""

import tilelang.language.common as T


@T.macro
def warp_increment(counter, index, result):
    mask = T.call_extern("uint32", "__activemask")
    group = T.call_extern("uint32", "__match_any_sync", mask, index)
    leader = T.call_extern("int32", "__ffs", group) - 1
    lane = T.get_thread_binding() % 32
    base = T.alloc_var("int32", init=0)
    if lane == leader:
        base = T.atomic_add(
            counter[index], T.call_extern("int32", "__popc", group), return_prev=True
        )
    start = T.call_extern("int32", "__shfl_sync", group, base, leader, 32)
    before = group & ((T.uint32(1) << T.uint32(lane)) - T.uint32(1))
    result[0] = start + T.call_extern("int32", "__popc", before)
