"""Packed symmetric index used by baseline contact assembly."""

import tilelang.language.common as T


def sym_index(i, j, d):
    a, b = T.min(i, j), T.max(i, j)
    return a * d - a * (a - 1) // 2 + b - a
