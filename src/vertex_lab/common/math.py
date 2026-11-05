# ruff: noqa: E741
"""Original local numerical laws expressed in TileLang, without CUDA helpers.

Adapted from the attributed Newton expressions in numerics.cuh (Apache-2.0).
All thread mapping is left to the enclosing tile program and layout inference.
"""

import tilelang.language.common as T


@T.macro
def packed_read(coefficients, reference, a, b):
    row = T.if_then_else((reference & 1) != 0, b, a)
    column = T.if_then_else((reference & 1) != 0, a, b)
    low, high = T.min(a, b), T.max(a, b)
    offset = T.if_then_else(
        (reference & 2) != 0,
        low * 3 - low * (low + 1) // 2 + high,
        row * 3 + column,
    )
    return coefficients[(reference >> 2) + offset]


def dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def cofactor(matrix, row, column):
    a, b, c, d = (row + 1) % 3, (row + 2) % 3, (column + 1) % 3, (column + 2) % 3
    return matrix[a, c] * matrix[b, d] - matrix[a, d] * matrix[b, c]


def determinant(a):
    return (
        a[0, 0] * (a[1, 1] * a[2, 2] - a[1, 2] * a[2, 1])
        - a[0, 1] * (a[1, 0] * a[2, 2] - a[1, 2] * a[2, 0])
        + a[0, 2] * (a[1, 0] * a[2, 1] - a[1, 1] * a[2, 0])
    )


def signed_floor(x, floor=1e-6):
    return T.copysign(T.max(T.abs(x), floor), x)


@T.macro
def cross(a, b, out):
    for k in T.unroll(3):
        out[k] = a[(k + 1) % 3] * b[(k + 2) % 3] - a[(k + 2) % 3] * b[(k + 1) % 3]


def sym_index(i, j, d):
    a, b = T.min(i, j), T.max(i, j)
    return a * d - a * (a - 1) // 2 + b - a
