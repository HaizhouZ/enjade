"""Hierarchical integer scan for contact CSR; no cross-block polling."""

import tilelang.language.common as T
from vertex_lab.common.fields import Field
from vertex_lab.common.tile_scan import block_offsets


from vertex_lab.aot.kernel_api import (
    make_prefix_tiles as make_prefix_tiles,
    make_prefix_totals as make_prefix_totals,
    make_prefix_add as make_prefix_add,
    ContactPrefix as ContactPrefix,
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
