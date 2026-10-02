"""Maintain identity-ordered contact CSR by merging births into surviving order."""

import tilelang.language.common as T
from .tile_backend import jit
from .fields import Field


@T.macro
def identity_greater(keys, world, a, b):
    sa, sb = a // 4, b // 4
    return (
        keys[world, 0, sa] > keys[world, 0, sb]
        or (
            keys[world, 0, sa] == keys[world, 0, sb]
            and keys[world, 1, sa] > keys[world, 1, sb]
        )
        or (
            keys[world, 0, sa] == keys[world, 0, sb]
            and keys[world, 1, sa] == keys[world, 1, sb]
            and keys[world, 2, sa] > keys[world, 2, sb]
        )
        or (
            keys[world, 0, sa] == keys[world, 0, sb]
            and keys[world, 1, sa] == keys[world, 1, sb]
            and keys[world, 2, sa] == keys[world, 2, sb]
            and a % 4 > b % 4
        )
    )


@jit
def make_contact_order(worlds, n, ni, cap, layout, tile=128):
    @T.prim_func
    def order_contacts(
        integers: T.Tensor((worlds, ni), "int32"),
        keys: T.Tensor((worlds, 3, cap), "int32"),
        control: T.Tensor((worlds, 4), "int32"),
        old_offsets: T.Tensor((worlds, 2, n + 1), "int32"),
        rank: T.Tensor((worlds, 4 * cap), "int32"),
        work: T.Tensor((worlds, 8 * cap), "int32"),
        births: T.Tensor((worlds, n), "int32"),
    ):
        with T.Kernel(T.ceildiv(n * worlds, tile), threads=128) as block:
            for lane in T.Parallel(tile):
                task = block * tile + lane
                world, vertex = task % worlds, task // worlds
                if vertex < n and control[world, 3] != 0:
                    lo = integers[world, layout[Field.contact_offsets] + vertex]
                    hi = integers[world, layout[Field.contact_offsets] + vertex + 1]
                    kept = T.alloc_var("int32", init=0)
                    for old in T.serial(
                        old_offsets[world, 1, vertex], old_offsets[world, 1, vertex + 1]
                    ):
                        entry = work[world, old]
                        if entry >= 0:
                            integers[world, layout[Field.contact_inc] + lo + kept] = (
                                entry
                            )
                            kept += 1
                    new_count = births[world, vertex]
                    # Only births lack a known order. Their workspace is separate
                    # from both surviving entries and the relocated output CSR.
                    for offset in T.serial(1, new_count):
                        entry = work[world, 4 * cap + lo + offset]
                        position = T.alloc_var("int32", init=offset)
                        searching = T.alloc_var("int32", init=1)
                        while position > 0 and searching != 0:
                            previous = work[world, 4 * cap + lo + position - 1]
                            if identity_greater(keys, world, previous, entry):
                                work[world, 4 * cap + lo + position] = previous
                                position -= 1
                            else:
                                searching = 0
                        work[world, 4 * cap + lo + position] = entry
                    # Merge backwards so a shifted survivor never overwrites an
                    # unread survivor. All writes belong to this vertex's span.
                    old_index = T.alloc_var("int32", init=kept - 1)
                    new_index = T.alloc_var("int32", init=new_count - 1)
                    output = T.alloc_var("int32", init=hi - 1)
                    while new_index >= 0:
                        merged = T.alloc_var(
                            "int32", init=work[world, 4 * cap + lo + new_index]
                        )
                        take_old = T.alloc_var("int32", init=0)
                        if old_index >= 0:
                            previous = integers[
                                world, layout[Field.contact_inc] + lo + old_index
                            ]
                            if identity_greater(keys, world, previous, merged):
                                take_old = 1
                                merged = previous
                        integers[world, layout[Field.contact_inc] + output] = merged
                        output -= 1
                        if take_old != 0:
                            old_index -= 1
                        else:
                            new_index -= 1
                    for pos in T.serial(lo, hi):
                        entry = integers[world, layout[Field.contact_inc] + pos]
                        rank[world, entry] = pos
                    old_offsets[world, 0, vertex] = lo
                    if vertex == n - 1:
                        old_offsets[world, 0, n] = hi
                elif vertex < n:
                    # Prediction can reuse the packed CSR; reconstruct from
                    # persistent ordinals without sorting unchanged contacts.
                    clean_lo = old_offsets[world, 0, vertex]
                    clean_hi = old_offsets[world, 0, vertex + 1]
                    for pos in T.serial(clean_lo, clean_hi):
                        integers[world, layout[Field.contact_inc] + pos] = work[
                            world, pos
                        ]

    return order_contacts
