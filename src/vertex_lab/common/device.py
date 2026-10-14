# ruff: noqa: E741
"""Block scans and warp-aggregated integer reservations."""

from math import prod

import tilelang.language.common as T


@T.macro
def block_offsets(Totals, Bases, world, blocks, tile=256):
    values = T.alloc_shared((tile,), "int32")
    carry = T.alloc_shared((1,), "int32")
    for owner in T.Parallel(1):
        carry[0] = 0
    T.sync_threads()
    for chunk in T.serial(T.ceildiv(blocks, tile)):
        for j in T.Parallel(tile):
            g = chunk * tile + j
            values[j] = 0
            if g > 0 and g < blocks:
                values[j] = Totals[world, g - 1]
            if j == 0:
                values[j] += carry[0]
        T.cumsum(values, values)
        for j in T.Parallel(tile):
            g = chunk * tile + j
            if g < blocks:
                Bases[world, g] = values[j]
        T.sync_threads()
        for owner in T.Parallel(1):
            carry[0] = values[tile - 1]
        T.sync_threads()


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


def world_view(tensor, axis, world, width=1):
    shape = tuple(tensor.shape)
    strides = tuple(prod(shape[i + 1 :]) for i in range(len(shape)))
    # Disabled operands retain a single dummy world and must not be offset.
    selected = T.if_then_else(shape[axis] == 1, 0, world)
    extent = 1 if width == 1 else T.min(width, shape[axis] - selected)
    return T.make_tensor(
        tensor.access_ptr("rw", offset=selected * strides[axis]),
        tuple(extent if i == axis else dim for i, dim in enumerate(shape)),
        tensor.dtype,
        strides=strides,
    )
