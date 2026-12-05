# ruff: noqa: E741
"""Original local numerical laws expressed with CuTe native operations.

Adapted from the attributed Newton expressions in numerics.cuh (Apache-2.0).
"""
from cutlass import cute
import cutlass


@cute.jit
def packed_read(coefficients, reference, a, b):
    row = b if (reference & 1) != 0 else a
    column = a if (reference & 1) != 0 else b
    low, high = min(a, b), max(a, b)
    offset = low * 3 - low * (low + 1) // 2 + high if (reference & 2) != 0 else row * 3 + column
    return coefficients[(reference >> 2) + offset]


@cute.jit
def dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


@cute.jit
def cofactor(matrix, row, column):
    a, b, c, d = (row + 1) % 3, (row + 2) % 3, (column + 1) % 3, (column + 2) % 3
    return matrix[a, c] * matrix[b, d] - matrix[a, d] * matrix[b, c]


@cute.jit
def determinant(a):
    return (
        a[0, 0] * (a[1, 1] * a[2, 2] - a[1, 2] * a[2, 1])
        - a[0, 1] * (a[1, 0] * a[2, 2] - a[1, 2] * a[2, 0])
        + a[0, 2] * (a[1, 0] * a[2, 1] - a[1, 1] * a[2, 0])
    )


@cute.jit
def signed_floor(x, floor=1e-6):
    return cute.math.copysign(max(abs(x), floor), x)


@cute.jit
def cross(a, b, out):
    for k in cutlass.range_constexpr(3):
        out[k] = a[(k + 1) % 3] * b[(k + 2) % 3] - a[(k + 2) % 3] * b[(k + 1) % 3]


@cute.jit
def sym_index(i, j, d):
    a, b = min(i, j), max(i, j)
    return a * d - a * (a - 1) // 2 + b - a


@cute.extern(name="__nv_nextafterf", overloaded=False)
def nextafter(value: cutlass.Float32, toward: cutlass.Float32) -> cutlass.Float32:
    ...


@cute.extern(name="__nv_ilogbf", overloaded=False)
def ilogbf(value: cutlass.Float32) -> cutlass.Int32:
    ...


@cute.extern(name="__nv_ldexpf", overloaded=False)
def ldexp(value: cutlass.Float32, exponent: cutlass.Int32) -> cutlass.Float32:
    ...
