"""Hierarchical integer scan for contact CSR; no cross-block polling."""

import torch
import tilelang.language.common as T
from .tile_backend import jit
from .fields import Field


@jit
def make_prefix_tiles(worlds, n, ni, tile=256):
    blocks = (n + tile) // tile

    @T.prim_func
    def main(
        AllI: T.Tensor((worlds * ni,), "int32"),
        Degrees: T.Tensor((worlds * (n + 1),), "int32"),
        Totals: T.Tensor((worlds, blocks), "int32"),
    ):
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


@jit
def make_prefix_totals(worlds, n, ni, cap, tile=256):
    blocks = (n + tile) // tile
    extent = 1 << (blocks - 1).bit_length()

    @T.prim_func
    def main(
        AllI: T.Tensor((worlds * ni,), "int32"),
        Count: T.Tensor((worlds * 3,), "int32"),
        Totals: T.Tensor((worlds, blocks), "int32"),
        Bases: T.Tensor((worlds, blocks), "int32"),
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

    return main


@jit
def make_prefix_add(worlds, n, ni, tile=256):
    blocks = (n + tile) // tile

    @T.prim_func
    def main(
        AllI: T.Tensor((worlds * ni,), "int32"),
        Bases: T.Tensor((worlds, blocks), "int32"),
    ):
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


class ContactPrefix:
    def __init__(self, worlds, n, ni, cap):
        blocks = (n + 256) // 256
        self.totals = torch.empty((worlds, blocks), dtype=torch.int32, device="cuda")
        self.bases = torch.empty_like(self.totals)
        self.tiles = make_prefix_tiles(worlds, n, ni)
        self.scan = make_prefix_totals(worlds, n, ni, cap)
        self.add = make_prefix_add(worlds, n, ni)

    def __call__(self, *args):
        self.tiles(args[0], args[11], self.totals)
        self.scan(args[0], args[2], self.totals, self.bases)
        self.add(args[0], self.bases)
