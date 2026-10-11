# ruff: noqa: E741
"""Direct TileLang kernels for nonlocal refresh."""

import tilelang.language.common as T
from .fields import Field
from .tile_contact_slots import slot_hash
from .tile_scan import block_offsets


from vertex_lab.kernel_api import (
    make_refresh_tiles as make_refresh_tiles,
    make_refresh_scan as make_refresh_scan,
    make_refresh_scatter as make_refresh_scatter,
)


def refresh_tiles_program(tile=256, preserve_csr=False):
    worlds, n, ni, cap, hash_size, blocks = (
        T.dynamic(x) for x in ("worlds", "n", "ni", "cap", "hash_size", "blocks")
    )

    @T.prim_func
    def main(
        ArgAllI: T.Tensor((worlds, ni), "int32"),
        ArgDegrees: T.Tensor((worlds, n + 1), "int32"),
        Totals: T.Tensor((worlds, blocks), "int32"),
        Table: T.Tensor((worlds, hash_size), "int32"),
        Control: T.Tensor((worlds, 4), "int32"),
        OldOffsets: T.Tensor((worlds, 2, n + 1), "int32"),
        OrderWork: T.Tensor((worlds, 8 * cap), "int32"),
        TableEntries: T.Tensor((worlds, cap + 1), "int32"),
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
                for step in T.serial(T.ceildiv(TableEntries[world, cap], jobs * tile)):
                    for j in T.Parallel(tile):
                        entry = (step * jobs + block) * tile + j
                        if entry < TableEntries[world, cap]:
                            Table[world, TableEntries[world, entry]] = cap

    return main


def refresh_scan_program(preserve_csr=False):
    worlds, ni, cap, blocks = (T.dynamic(x) for x in ("worlds", "ni", "cap", "blocks"))

    @T.prim_func
    def main(
        ArgAllI: T.Tensor((worlds, ni), "int32"),
        ArgCount: T.Tensor((worlds, 3), "int32"),
        Totals: T.Tensor((worlds, blocks), "int32"),
        Bases: T.Tensor((worlds, blocks), "int32"),
        PlaneCounts: T.Tensor((worlds,), "int32"),
        Control: T.Tensor((worlds, 4), "int32"),
        TableEntries: T.Tensor((worlds, cap + 1), "int32"),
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
            if Control[world, 3] != 0:
                # All old occupied locations were cleared by the preceding
                # kernel. Never reset this in that parallel clearing kernel.
                TableEntries[world, cap] = 0

    return main


def refresh_scatter_program(tile=128, preserve_csr=False):
    worlds, n, ni, cap, size, prefix_blocks = (
        T.dynamic(x) for x in ("worlds", "n", "ni", "cap", "size", "prefix_blocks")
    )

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
                                            Table[world, location],
                                            value,
                                            return_prev=True,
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
