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
def make_serial_contact_order(worlds, n, ni, cap, layout, tile=128):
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


@jit
def make_stage_survivors(worlds, n, ni, cap, layout):
    @T.prim_func
    def stage_survivors(
        integers: T.Tensor((worlds, ni), "int32"),
        control: T.Tensor((worlds, 4), "int32"),
        old_offsets: T.Tensor((worlds, 2, n + 1), "int32"),
        work: T.Tensor((worlds, 8 * cap), "int32"),
    ):
        with T.Kernel(n, worlds, threads=128) as (vertex, world):
            prefix = T.alloc_shared((128,), "int32")
            base = T.alloc_shared((1,), "int32")
            if control[world, 3] != 0:
                lo = integers[world, layout[Field.contact_offsets] + vertex]
                old_lo = old_offsets[world, 1, vertex]
                old_hi = old_offsets[world, 1, vertex + 1]
                for lane in T.Parallel(128):
                    if lane == 0:
                        base[0] = 0
                T.sync_threads()
                for step in T.serial(T.ceildiv(old_hi - old_lo, 128)):
                    for lane in T.Parallel(128):
                        pos = old_lo + step * 128 + lane
                        prefix[lane] = 0
                        if pos < old_hi:
                            prefix[lane] = T.int32(work[world, pos] >= 0)
                    T.cumsum(prefix, prefix)
                    T.sync_threads()
                    for lane in T.Parallel(128):
                        pos = old_lo + step * 128 + lane
                        if pos < old_hi:
                            entry = work[world, pos]
                            if entry >= 0:
                                integers[
                                    world,
                                    layout[Field.contact_inc]
                                    + lo
                                    + base[0]
                                    + prefix[lane]
                                    - 1,
                                ] = entry
                    T.sync_threads()
                    for lane in T.Parallel(128):
                        if lane == 0:
                            base[0] += prefix[127]
                    T.sync_threads()

    return stage_survivors


@jit
def make_parallel_contact_order(worlds, n, ni, cap, layout):
    @T.prim_func
    def order_contacts_parallel(
        integers: T.Tensor((worlds, ni), "int32"),
        keys: T.Tensor((worlds, 3, cap), "int32"),
        control: T.Tensor((worlds, 4), "int32"),
        old_offsets: T.Tensor((worlds, 2, n + 1), "int32"),
        rank: T.Tensor((worlds, 4 * cap), "int32"),
        work: T.Tensor((worlds, 8 * cap), "int32"),
        births: T.Tensor((worlds, n), "int32"),
    ):
        with T.Kernel(n, worlds, threads=128) as (vertex, world):
            lo = integers[world, layout[Field.contact_offsets] + vertex]
            hi = integers[world, layout[Field.contact_offsets] + vertex + 1]
            if control[world, 3] != 0:
                new_count = births[world, vertex]
                kept_count = T.alloc_var("int32", init=hi - lo - new_count)
                width = T.alloc_var("int32", init=1)
                source = T.alloc_var("int32", init=4 * cap)
                while width < new_count:
                    target = 4 * cap - source
                    for step in T.serial(T.ceildiv(new_count, 128)):
                        for lane in T.Parallel(128):
                            j = step * 128 + lane
                            if j < new_count:
                                entry = work[world, source + lo + j]
                                base = j // (2 * width) * (2 * width)
                                mid = T.min(base + width, new_count)
                                end = T.min(base + 2 * width, new_count)
                                left = j < mid
                                lower = T.alloc_var(
                                    "int32", init=T.if_then_else(left, mid, base)
                                )
                                upper = T.alloc_var(
                                    "int32", init=T.if_then_else(left, end, mid)
                                )
                                begin = T.if_then_else(left, mid, base)
                                while lower < upper:
                                    probe = (lower + upper) // 2
                                    other = work[world, source + lo + probe]
                                    take = T.if_then_else(
                                        left,
                                        identity_greater(keys, world, entry, other),
                                        not identity_greater(keys, world, other, entry),
                                    )
                                    if take:
                                        lower = probe + 1
                                    else:
                                        upper = probe
                                destination = (
                                    base
                                    + j
                                    - T.if_then_else(left, base, mid)
                                    + lower
                                    - begin
                                )
                                work[world, target + lo + destination] = entry
                    T.sync_threads()
                    source = target
                    width *= 2
                if source != 4 * cap:
                    for step in T.serial(T.ceildiv(new_count, 128)):
                        for lane in T.Parallel(128):
                            j = step * 128 + lane
                            if j < new_count:
                                work[world, 4 * cap + lo + j] = work[world, lo + j]
                T.sync_threads()
                # The first half becomes the immutable survivor input for merge.
                for step in T.serial(T.ceildiv(kept_count, 128)):
                    for lane in T.Parallel(128):
                        j = step * 128 + lane
                        if j < kept_count:
                            work[world, lo + j] = integers[
                                world, layout[Field.contact_inc] + lo + j
                            ]
                T.sync_threads()
                for step in T.serial(T.ceildiv(hi - lo, 128)):
                    for lane in T.Parallel(128):
                        j = step * 128 + lane
                        if j < hi - lo:
                            old = j < kept_count
                            own = j - T.if_then_else(old, 0, kept_count)
                            entry = work[
                                world, lo + own + T.if_then_else(old, 0, 4 * cap)
                            ]
                            lower = T.alloc_var("int32", init=0)
                            upper = T.alloc_var(
                                "int32", init=T.if_then_else(old, new_count, kept_count)
                            )
                            partner = T.if_then_else(old, 4 * cap, 0)
                            while lower < upper:
                                probe = (lower + upper) // 2
                                other = work[world, partner + lo + probe]
                                take = T.if_then_else(
                                    old,
                                    identity_greater(keys, world, entry, other),
                                    not identity_greater(keys, world, other, entry),
                                )
                                if take:
                                    lower = probe + 1
                                else:
                                    upper = probe
                            position = lo + own + lower
                            integers[world, layout[Field.contact_inc] + position] = (
                                entry
                            )
                            rank[world, entry] = position
                for lane in T.Parallel(128):
                    if lane == 0:
                        old_offsets[world, 0, vertex] = lo
                        if vertex == n - 1:
                            old_offsets[world, 0, n] = hi
            else:
                clean_lo = old_offsets[world, 0, vertex]
                clean_hi = old_offsets[world, 0, vertex + 1]
                for step in T.serial(T.ceildiv(clean_hi - clean_lo, 128)):
                    for lane in T.Parallel(128):
                        pos = clean_lo + step * 128 + lane
                        if pos < clean_hi:
                            integers[world, layout[Field.contact_inc] + pos] = work[
                                world, pos
                            ]

    return order_contacts_parallel


def make_contact_order(worlds, n, ni, cap, layout, tile=128):
    # Small proxy meshes concentrate thousands of contacts on a few vertices.
    # Preserve the established large-mesh schedule until measured independently.
    if n <= 1024:
        stage = make_stage_survivors(worlds, n, ni, cap, layout)
        parallel = make_parallel_contact_order(worlds, n, ni, cap, layout)

        def order(integers, keys, control, old_offsets, rank, work, births):
            # Old and new vertex spans can overlap across blocks. Finish all old
            # reads before either half of work is reused by the parallel sorter.
            stage(integers, control, old_offsets, work)
            parallel(integers, keys, control, old_offsets, rank, work, births)

        return order
    return make_serial_contact_order(worlds, n, ni, cap, layout, tile)
