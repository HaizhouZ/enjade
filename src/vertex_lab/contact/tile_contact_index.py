# SPDX-License-Identifier: Apache-2.0
# ruff: noqa: E741
"""Ordered contact incidence, prefix counts and refresh publication."""

import tilelang.language.common as T
from vertex_lab.common.fields import Field
from vertex_lab.common.tile_scan import block_offsets
from vertex_lab.aot.kernel_api import (
    make_prefix_tiles as make_prefix_tiles,
    make_prefix_totals as make_prefix_totals,
    make_prefix_add as make_prefix_add,
    ContactPrefix as ContactPrefix,
)
from vertex_lab.aot.kernel_api import (
    make_refresh_tiles as make_refresh_tiles,
    make_refresh_scan as make_refresh_scan,
    make_refresh_scatter as make_refresh_scatter,
)
from vertex_lab.aot.kernel_api import (
    make_contact_order as make_contact_order,
    make_serial_contact_order as make_serial_contact_order,
    make_stage_survivors as make_stage_survivors,
    make_parallel_contact_order as make_parallel_contact_order,
)


def prefix_tiles_program(tile=256):
    worlds, n, ni, blocks = (T.dynamic(x) for x in ("worlds", "n", "ni", "blocks"))

    @T.prim_func
    def main(
        ArgAllI: T.Tensor((worlds, ni), "int32"),
        ArgDegrees: T.Tensor((worlds, n + 1), "int32"),
        Totals: T.Tensor((worlds, blocks), "int32"),
    ):
        AllI = T.make_tensor(ArgAllI.access_ptr("rw"), (worlds * ni,), "int32")
        Degrees = T.make_tensor(
            ArgDegrees.access_ptr("rw"), (worlds * (n + 1),), "int32"
        )
        with T.Kernel(blocks, worlds) as (block, world):
            Row = T.make_tensor(
                AllI.access_ptr("rw", offset=world * ni), (ni,), "int32"
            )
            values = T.alloc_shared((tile,), "int32")
            for j in T.Parallel(tile):
                v = block * tile + j
                values[j] = 0
                if v <= n:
                    values[j] = Degrees[world * (n + 1) + v]
            T.cumsum(values, values)
            for j in T.Parallel(tile):
                v = block * tile + j
                if v <= n:
                    Row[Row[Field.contact_offsets] + v] = values[j]
            Totals[world, block] = values[tile - 1]

    return main


def prefix_totals_program():
    worlds, ni, blocks = (T.dynamic(x) for x in ("worlds", "ni", "blocks"))

    @T.prim_func
    def main(
        ArgAllI: T.Tensor((worlds, ni), "int32"),
        ArgCount: T.Tensor((worlds, 3), "int32"),
        Totals: T.Tensor((worlds, blocks), "int32"),
        Bases: T.Tensor((worlds, blocks), "int32"),
        cap: T.int32,
    ):
        AllI = T.make_tensor(ArgAllI.access_ptr("rw"), (worlds * ni,), "int32")
        Count = T.make_tensor(ArgCount.access_ptr("rw"), (worlds * 3,), "int32")
        with T.Kernel(worlds) as world:
            block_offsets(Totals, Bases, world, blocks)
            AllI[world * ni + Field.candidate_count] = T.min(Count[world * 3], cap)
            AllI[world * ni + Field.contact_count] = T.min(Count[world * 3 + 1], cap)

    return main


def prefix_add_program(tile=256):
    worlds, ni, blocks = (T.dynamic(x) for x in ("worlds", "ni", "blocks"))

    @T.prim_func
    def main(
        ArgAllI: T.Tensor((worlds, ni), "int32"),
        Bases: T.Tensor((worlds, blocks), "int32"),
        n: T.int32,
    ):
        AllI = T.make_tensor(ArgAllI.access_ptr("rw"), (worlds * ni,), "int32")
        with T.Kernel(blocks, worlds) as (block, world):
            Row = T.make_tensor(
                AllI.access_ptr("rw", offset=world * ni), (ni,), "int32"
            )
            for j in T.Parallel(tile):
                v = block * tile + j
                if v <= n:
                    offset = Row[Field.contact_offsets] + v
                    Row[offset] += Bases[world, block]

    return main


def refresh_tiles_program(tile=256, preserve_csr=False):
    worlds, n, ni, cap, hash_size, blocks = (
        T.dynamic(x) for x in ("worlds", "n", "ni", "cap", "hash_size", "blocks")
    )

    @T.prim_func
    def main(
        ArgAllI: T.Tensor((worlds, ni), "int32"),
        ArgDegrees: T.Tensor((worlds, n + 1), "int32"),
        Totals: T.Tensor((worlds, blocks), "int32"),
        Control: T.Tensor((worlds, 4), "int32"),
        OldOffsets: T.Tensor((worlds, 2, n + 1), "int32"),
        OrderWork: T.Tensor((worlds, 8 * cap), "int32"),
        jobs: T.int32,
    ):
        Degrees = T.make_tensor(
            ArgDegrees.access_ptr("rw"), (worlds * (n + 1),), "int32"
        )
        with T.Kernel(jobs, worlds) as (block, world):
            values = T.alloc_shared((tile,), "int32")
            if block < blocks and (
                not preserve_csr or Control[world, 3] != 0 or Control[world, 0] == 1
            ):
                for j in T.Parallel(tile):
                    v = block * tile + j
                    values[j] = 0
                    if v <= n:
                        values[j] = Degrees[world * (n + 1) + v]
                T.cumsum(values, values)
                for j in T.Parallel(tile):
                    v = block * tile + j
                    if v <= n:
                        Degrees[world * (n + 1) + v] = values[j]
                Totals[world, block] = values[tile - 1]
            if Control[world, 3] != 0:
                for j in T.Parallel(tile):
                    v = block * tile + j
                    if v <= n:
                        OldOffsets[world, 1, v] = OldOffsets[world, 0, v]
                old_extent = OldOffsets[world, 0, n]
                for step in T.serial(T.ceildiv(old_extent, jobs * tile)):
                    for j in T.Parallel(tile):
                        entry = (step * jobs + block) * tile + j
                        if entry < old_extent:
                            OrderWork[world, entry] = -1

    return main


def refresh_scan_program(preserve_csr=False):
    worlds, ni, blocks = (T.dynamic(x) for x in ("worlds", "ni", "blocks"))

    @T.prim_func
    def main(
        ArgAllI: T.Tensor((worlds, ni), "int32"),
        ArgCount: T.Tensor((worlds, 3), "int32"),
        Totals: T.Tensor((worlds, blocks), "int32"),
        Bases: T.Tensor((worlds, blocks), "int32"),
        PlaneCounts: T.Tensor((worlds,), "int32"),
        Control: T.Tensor((worlds, 4), "int32"),
        cap: T.int32,
    ):
        AllI = T.make_tensor(ArgAllI.access_ptr("rw"), (worlds * ni,), "int32")
        Count = T.make_tensor(ArgCount.access_ptr("rw"), (worlds * 3,), "int32")
        with T.Kernel(worlds) as world:
            if not preserve_csr or Control[world, 3] != 0 or Control[world, 0] == 1:
                block_offsets(Totals, Bases, world, blocks)
            AllI[world * ni + Field.candidate_count] = T.min(Count[world * 3], cap)
            AllI[world * ni + Field.contact_count] = T.min(Count[world * 3 + 1], cap)
            if Count[world * 3 + 1] + PlaneCounts[world] > cap:
                T.atomic_or(Count[world * 3 + 2], 1)

    return main


def refresh_scatter_program(tile=128, preserve_csr=False):
    worlds, n, ni, cap, size, prefix_blocks = (
        T.dynamic(x) for x in ("worlds", "n", "ni", "cap", "size", "prefix_blocks")
    )

    @T.prim_func
    def main(
        I: T.Tensor((worlds, ni), "int32"),
        Counts: T.Tensor((worlds, 3), "int32"),
        Keys: T.Tensor((worlds, 2, cap), "int32"),
        Ids: T.Tensor((worlds, 4, cap), "int32"),
        Control: T.Tensor((worlds, 4), "int32"),
        Rows: T.Tensor((worlds, cap), "int32"),
        Degrees: T.Tensor((worlds, n + 1), "int32"),
        Cursor: T.Tensor((worlds, n), "int32"),
        IncPrevious: T.Tensor((1, cap * 4, 2, worlds), "float32"),
        Bases: T.Tensor((worlds, prefix_blocks), "int32"),
        PlaneCounts: T.Tensor((worlds,), "int32"),
        OrderRank: T.Tensor((worlds, 4 * cap), "int32"),
        OrderWork: T.Tensor((worlds, 8 * cap), "int32"),
        jobs: T.int32,
    ):
        layout = T.make_tensor(I.access_ptr("rw"), (ni,), "int32")
        with T.Kernel(jobs, worlds) as (bx, world_block):
            world = world_block
            if not preserve_csr or Control[world, 3] != 0 or Control[world, 0] == 1:
                for step in T.serial(
                    T.ceildiv(
                        T.max(
                            T.min(Counts[world, 0], cap), T.min(Counts[world, 1], cap)
                        ),
                        jobs * tile,
                    )
                ):
                    for j in T.Parallel(tile):
                        row = (step * jobs + bx) * tile + j
                        if row < T.min(Counts[world, 0], cap):
                            for h in T.unroll(4):
                                vertex = I[
                                    world,
                                    layout[Field.dat_candidates] + 5 * row + h + 1,
                                ]
                                was_set = T.atomic_max(
                                    I[world, layout[Field.dat_mask] + vertex],
                                    1,
                                    return_prev=True,
                                )
                                if was_set == 0:
                                    item = T.atomic_add(
                                        I[world, Field.dat_vertex_count],
                                        1,
                                        return_prev=True,
                                    )
                                    I[world, layout[Field.dat_vertices] + item] = vertex
                        if row < T.min(Counts[world, 1], cap):
                            slot = Rows[world, row]
                            if slot >= 0:
                                for h in T.unroll(4):
                                    vertex = Ids[world, h, slot]
                                    if vertex >= 0:
                                        entry = 4 * slot + h
                                        previous = OrderRank[world, entry]
                                        if previous >= 0:
                                            OrderWork[world, previous] = entry
                                        else:
                                            target = T.atomic_add(
                                                Cursor[world, vertex],
                                                1,
                                                return_prev=True,
                                            )
                                            inc = (
                                                Degrees[world, vertex]
                                                + Bases[world, vertex // 256]
                                                + target
                                            )
                                            OrderWork[world, 4 * cap + inc] = entry
            if bx == 0 and Counts[world, 1] + PlaneCounts[world] > cap:
                T.atomic_or(Counts[world, 2], 1)
            extent = T.alloc_var("int32", init=0)
            if not preserve_csr or Control[world, 3] != 0 or Control[world, 0] == 1:
                for offset_step in T.serial(T.ceildiv(n + 1, jobs * tile)):
                    for j in T.Parallel(tile):
                        vertex = (offset_step * jobs + bx) * tile + j
                        if vertex <= n:
                            I[world, layout[Field.contact_offsets] + vertex] = (
                                Degrees[world, vertex] + Bases[world, vertex // 256]
                            )
                extent = Degrees[world, n] + Bases[world, n // 256]
            else:
                extent = I[world, layout[Field.contact_offsets] + n]
            for step in T.serial(T.ceildiv(extent, jobs * tile)):
                for j in T.Parallel(tile):
                    inc = (step * jobs + bx) * tile + j
                    if inc < extent:
                        IncPrevious[0, inc, 0, world] = 0.0
                        IncPrevious[0, inc, 1, world] = 0.0

    return main


def reuse_refresh_tiles_program(tile=256):
    return refresh_tiles_program(tile, preserve_csr=True)


def reuse_refresh_scan_program():
    return refresh_scan_program(preserve_csr=True)


def reuse_refresh_scatter_program(tile=128):
    return refresh_scatter_program(tile, preserve_csr=True)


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
            and a % 4 > b % 4
        )
    )


@T.macro
def order_vertex(
    integers,
    keys,
    control,
    old_offsets,
    rank,
    work,
    births,
    n,
    cap,
    layout,
    world,
    vertex,
    preserve_csr=False,
    workers=1,
    lane=0,
):
    if vertex < n and control[world, 3] != 0:
        lo = integers[world, layout[Field.contact_offsets] + vertex]
        hi = integers[world, layout[Field.contact_offsets] + vertex + 1]
        # An unchanged span with no births still contains every old entry.
        # No other publisher writes these preserved physical CSR entries.
        if (
            not preserve_csr
            or births[world, vertex] != 0
            or lo != old_offsets[world, 1, vertex]
            or hi != old_offsets[world, 1, vertex + 1]
        ):
            kept = T.alloc_var("int32", init=0)
            old_lo = old_offsets[world, 1, vertex]
            old_hi = old_offsets[world, 1, vertex + 1]
            if workers > 1:
                warp_lane = T.get_thread_binding() % 32
                group_mask = ((T.uint32(1) << workers) - 1) << (warp_lane - lane)
            for step in T.serial(T.ceildiv(old_hi - old_lo, workers)):
                old = old_lo + step * workers + lane
                survivor_entry = T.alloc_var("int32", init=-1)
                if old < old_hi:
                    survivor_entry = work[world, old]
                survivor_offset = T.alloc_var("int32", init=0)
                survivor_count = T.alloc_var("int32", init=T.int32(survivor_entry >= 0))
                if workers > 1:
                    mask = (
                        T.call_extern(
                            "uint32", "__ballot_sync", group_mask, survivor_entry >= 0
                        )
                        & group_mask
                    )
                    before = mask & ((T.uint32(1) << warp_lane) - 1)
                    survivor_offset = T.call_extern("int32", "__popc", before)
                    survivor_count = T.call_extern("int32", "__popc", mask)
                if survivor_entry >= 0:
                    integers[
                        world, layout[Field.contact_inc] + lo + kept + survivor_offset
                    ] = survivor_entry
                kept += survivor_count
            if workers > 1:
                T.evaluate(T.call_extern("void", "__syncwarp", group_mask))
            if lane == 0:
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
            if workers > 1:
                T.evaluate(T.call_extern("void", "__syncwarp", group_mask))
            for step in T.serial(T.ceildiv(hi - lo, workers)):
                pos = lo + step * workers + lane
                if pos < hi:
                    entry = integers[world, layout[Field.contact_inc] + pos]
                    rank[world, entry] = pos
        if lane == 0:
            old_offsets[world, 0, vertex] = lo
            if vertex == n - 1:
                old_offsets[world, 0, n] = hi
    elif vertex < n and not preserve_csr:
        # Prediction can reuse the packed CSR; reconstruct from
        # persistent ordinals without sorting unchanged contacts.
        clean_lo = old_offsets[world, 0, vertex]
        clean_hi = old_offsets[world, 0, vertex + 1]
        for pos in T.serial(clean_lo, clean_hi):
            integers[world, layout[Field.contact_inc] + pos] = work[world, pos]


def serial_contact_order_program(tile=128, preserve_csr=False):
    workers = 8 if preserve_csr else 1
    worlds, n, ni, cap = (T.dynamic(x) for x in ("worlds", "n", "ni", "cap"))

    @T.prim_func
    def order_contacts(
        integers: T.Tensor((worlds, ni), "int32"),
        keys: T.Tensor((worlds, 2, cap), "int32"),
        control: T.Tensor((worlds, 4), "int32"),
        old_offsets: T.Tensor((worlds, 2, n + 1), "int32"),
        rank: T.Tensor((worlds, 4 * cap), "int32"),
        work: T.Tensor((worlds, 8 * cap), "int32"),
        births: T.Tensor((worlds, n), "int32"),
    ):
        layout = T.make_tensor(integers.access_ptr("rw"), (ni,), "int32")
        with T.Kernel(T.ceildiv(n * worlds * workers, tile), threads=128) as block:
            for lane in T.Parallel(tile):
                task = (block * tile + lane) // workers
                world, vertex = task % worlds, task // worlds
                order_vertex(
                    integers,
                    keys,
                    control,
                    old_offsets,
                    rank,
                    work,
                    births,
                    n,
                    cap,
                    layout,
                    world,
                    vertex,
                    preserve_csr,
                    workers,
                    lane % workers,
                )

    return order_contacts


def stage_survivors_program():
    worlds, n, ni, cap = (T.dynamic(x) for x in ("worlds", "n", "ni", "cap"))

    @T.prim_func
    def stage_survivors(
        integers: T.Tensor((worlds, ni), "int32"),
        control: T.Tensor((worlds, 4), "int32"),
        old_offsets: T.Tensor((worlds, 2, n + 1), "int32"),
        work: T.Tensor((worlds, 8 * cap), "int32"),
    ):
        layout = T.make_tensor(integers.access_ptr("rw"), (ni,), "int32")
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


def parallel_contact_order_program(preserve_csr=False):
    worlds, n, ni, cap = (T.dynamic(x) for x in ("worlds", "n", "ni", "cap"))

    @T.prim_func
    def order_contacts_parallel(
        integers: T.Tensor((worlds, ni), "int32"),
        keys: T.Tensor((worlds, 2, cap), "int32"),
        control: T.Tensor((worlds, 4), "int32"),
        old_offsets: T.Tensor((worlds, 2, n + 1), "int32"),
        rank: T.Tensor((worlds, 4 * cap), "int32"),
        work: T.Tensor((worlds, 8 * cap), "int32"),
        births: T.Tensor((worlds, n), "int32"),
    ):
        layout = T.make_tensor(integers.access_ptr("rw"), (ni,), "int32")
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
            elif not preserve_csr:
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


def reuse_serial_contact_order_program(tile=128):
    return serial_contact_order_program(tile, preserve_csr=True)


def reuse_parallel_contact_order_program():
    return parallel_contact_order_program(preserve_csr=True)
