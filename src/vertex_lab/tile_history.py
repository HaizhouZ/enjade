# ruff: noqa: E741
"""Complete-key hash indexing without backend-specific compare-and-swap."""

import tilelang.language.common as T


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
