# ruff: noqa: E741
"""Direct TileLang kernels for nonlocal refresh."""

import tilelang.language.common as T
from .tile_backend import jit
from .fields import Field
from .tile_contact_slots import slot_hash


@jit
def make_refresh_tiles(cap, n, ni, tile, worlds, layout):
    hash_size = 1 << (2 * cap - 1).bit_length()
    blocks = (n + tile) // tile
    jobs = (
        max(blocks, min(T.ceildiv(hash_size, tile), max(1, 128 // worlds)))
        if n <= 1024
        else blocks
    )

    @T.prim_func
    def main(
        AllI: T.Tensor((worlds * ni,), "int32"),
        Degrees: T.Tensor((worlds * (n + 1),), "int32"),
        Totals: T.Tensor((worlds, blocks), "int32"),
        Table: T.Tensor((worlds, hash_size), "int32"),
        Control: T.Tensor((worlds, 4), "int32"),
        OldOffsets: T.Tensor((worlds, 2, n + 1), "int32"),
        OrderWork: T.Tensor((worlds, 8 * cap), "int32"),
        TableEntries: T.Tensor((worlds, cap + 1), "int32"),
    ):
        with T.Kernel(jobs, worlds) as (block, world):
            values = T.alloc_shared((tile,), "int32")
            if block < blocks:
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
                for step in T.serial(T.ceildiv(TableEntries[world, cap], jobs * tile)):
                    for j in T.Parallel(tile):
                        entry = (step * jobs + block) * tile + j
                        if entry < TableEntries[world, cap]:
                            Table[world, TableEntries[world, entry]] = cap

    return main


@jit
def make_refresh_scan(cap, n, ni, tile, worlds):
    blocks = (n + tile) // tile
    extent = 1 << (blocks - 1).bit_length()

    @T.prim_func
    def main(
        AllI: T.Tensor((worlds * ni,), "int32"),
        Count: T.Tensor((worlds * 3,), "int32"),
        Totals: T.Tensor((worlds, blocks), "int32"),
        Bases: T.Tensor((worlds, blocks), "int32"),
        PlaneCounts: T.Tensor((worlds,), "int32"),
        Control: T.Tensor((worlds, 4), "int32"),
        TableEntries: T.Tensor((worlds, cap + 1), "int32"),
    ):
        with T.Kernel(worlds) as world:
            values = T.alloc_fragment((extent,), "int32")
            scanned = T.alloc_fragment((extent,), "int32")
            for j in T.Parallel(extent):
                values[j] = 0
                if j > 0 and j <= blocks:
                    values[j] = Totals[world, j - 1]
            T.cumsum(values, scanned)
            for j in T.Parallel(blocks):
                Bases[world, j] = scanned[j]
            AllI[world * ni + Field.candidate_count] = T.min(Count[world * 3], cap)
            AllI[world * ni + Field.contact_count] = T.min(Count[world * 3 + 1], cap)
            if Count[world * 3 + 1] + PlaneCounts[world] > cap:
                T.atomic_or(Count[world * 3 + 2], 1)
            if Control[world, 3] != 0:
                # All old occupied locations were cleared by the preceding
                # kernel. Never reset this in that parallel clearing kernel.
                TableEntries[world, cap] = 0

    return main


@jit
def make_refresh_scatter(cap, layout, n, ni, tile, worlds):
    prefix_blocks = (n + 256) // 256
    size = 1 << (2 * cap - 1).bit_length()
    jobs = max(1, T.ceildiv(n, tile))
    if n <= 1024:
        jobs = max(jobs, min(T.ceildiv(cap, tile), max(1, 128 // worlds)))

    @T.prim_func
    def main(
        I: T.Tensor((worlds, ni), "int32"),
        Counts: T.Tensor((worlds, 3), "int32"),
        Keys: T.Tensor((worlds, 3, cap), "int32"),
        Ids: T.Tensor((worlds, 4, cap), "int32"),
        Control: T.Tensor((worlds, 4), "int32"),
        Rows: T.Tensor((worlds, cap), "int32"),
        Table: T.Tensor((worlds, size), "int32"),
        Degrees: T.Tensor((worlds, n + 1), "int32"),
        Cursor: T.Tensor((worlds, n), "int32"),
        IncPrevious: T.Tensor((1, cap * 4, 2, worlds), "float32"),
        Bases: T.Tensor((worlds, prefix_blocks), "int32"),
        PlaneCounts: T.Tensor((worlds,), "int32"),
        OrderRank: T.Tensor((worlds, 4 * cap), "int32"),
        OrderWork: T.Tensor((worlds, 8 * cap), "int32"),
        TableEntries: T.Tensor((worlds, cap + 1), "int32"),
    ):
        with T.Kernel(jobs, worlds) as (bx, world_block):
            world = world_block
            for step in T.serial(
                T.ceildiv(
                    T.max(T.min(Counts[world, 0], cap), T.min(Counts[world, 1], cap)),
                    jobs * tile,
                )
            ):
                for j in T.Parallel(tile):
                    row = (step * jobs + bx) * tile + j
                    if row < T.min(Counts[world, 0], cap):
                        for h in T.unroll(4):
                            vertex = I[
                                world, layout[Field.dat_candidates] + 5 * row + h + 1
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
                            if Control[world, 3] != 0:
                                value = T.alloc_var("int32", init=slot)
                                location = T.alloc_var(
                                    "int32",
                                    init=slot_hash(
                                        Keys[world, 0, slot],
                                        Keys[world, 1, slot],
                                        Keys[world, 2, slot],
                                        size,
                                    ),
                                )
                                attempts = T.alloc_var("int32", init=0)
                                while value < cap and attempts < size:
                                    previous = T.atomic_min(
                                        Table[world, location], value, return_prev=True
                                    )
                                    if previous == cap:
                                        entry = T.atomic_add(
                                            TableEntries[world, cap],
                                            1,
                                            return_prev=True,
                                        )
                                        if entry < cap:
                                            TableEntries[world, entry] = location
                                        else:
                                            T.atomic_or(Counts[world, 2], 1)
                                    value = T.max(value, previous)
                                    location = location + 1 & size - 1
                                    attempts += 1
                                if value < cap:
                                    T.atomic_or(Counts[world, 2], 1)
            if bx == 0 and Counts[world, 1] + PlaneCounts[world] > cap:
                T.atomic_or(Counts[world, 2], 1)
            for offset_step in T.serial(T.ceildiv(n + 1, jobs * tile)):
                for j in T.Parallel(tile):
                    vertex = (offset_step * jobs + bx) * tile + j
                    if vertex <= n:
                        I[world, layout[Field.contact_offsets] + vertex] = (
                            Degrees[world, vertex] + Bases[world, vertex // 256]
                        )
            extent = Degrees[world, n] + Bases[world, n // 256]
            for step in T.serial(T.ceildiv(extent, jobs * tile)):
                for j in T.Parallel(tile):
                    inc = (step * jobs + bx) * tile + j
                    if inc < extent:
                        IncPrevious[0, inc, 0, world] = 0.0
                        IncPrevious[0, inc, 1, world] = 0.0

    return main
