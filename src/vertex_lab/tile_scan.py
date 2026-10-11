"""Fixed-tile integer scans; scene size changes loop bounds, never storage."""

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
