"""Complete-key hash indexing without backend-specific compare-and-swap."""

import tilelang.language.common as T
from .tile_backend import jit


@T.macro
def hash_slot(Keys, row, size):
    return T.int32(
        (
            T.uint32(Keys[row, 0]) * T.uint32(73856093)
            ^ T.uint32(Keys[row, 1]) * T.uint32(19349663)
            ^ T.uint32(Keys[row, 2]) * T.uint32(83492791)
        )
        & T.uint32(size - 1)
    )


@jit
def make_history_index(cap: int, size: int, tile: int = 128):
    @T.prim_func
    def main(
        Keys: T.Tensor((cap, 3), "int32"),
        Count: T.Tensor((1,), "int32"),
        Table: T.Tensor((size,), "int32"),
        Status: T.Tensor((3,), "int32"),
    ):
        with T.Kernel(T.ceildiv(cap, tile)) as bx:
            for j in T.Parallel(tile):
                row = T.alloc_var("int32", init=bx * tile + j)
                if row < Count[0]:
                    value = T.alloc_var("int32", init=row)
                    slot = T.alloc_var("int32", init=hash_slot(Keys, row, size))
                    steps = T.alloc_var("int32", init=0)
                    while value < cap and steps < size:
                        previous = T.alloc_var(
                            "int32",
                            init=T.atomic_min(Table[slot], value, return_prev=True),
                        )
                        value = T.max(value, previous)
                        slot = (slot + 1) & (size - 1)
                        steps += 1
                    if value < cap:
                        T.atomic_or(Status[2], 1)

    return main
