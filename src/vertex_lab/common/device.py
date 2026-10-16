# ruff: noqa: E741
"""Compile-time launch patterns and warp-aggregated integer reservations."""

from inspect import get_annotations

import tilelang.language as T
from vertex_lab.common.arguments import arguments


def elementwise(count, *, minimum_blocks=0):
    """Expand a typed per-item function into the existing 128-thread kernel.

    The first untyped argument is the item index. Remaining annotations define
    the flat ABI in declaration order. This decorator runs only during AOT.
    """

    def decorate(body):
        types = get_annotations(body)
        calculate = T.macro(body)
        blocks = T.ceildiv(count, 128)
        if minimum_blocks:
            blocks = T.max(blocks, minimum_blocks)

        @T.prim_func
        def main():
            values = tuple(vars(arguments(**types)).values())
            with T.Kernel(blocks, threads=128) as block:
                for lane in T.Parallel(128):
                    index = block * 128 + lane
                    if index < count:
                        calculate(index, *values)

        return main

    return decorate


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
