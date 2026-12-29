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


@cute.jit
def jacobi_columns(f, v, stretch, tolerance: cutlass.Constexpr = 1e-7):
    # One-sided Jacobi. Columns of f retain the left singular vectors
    # multiplied by their respective stretches, including the signed frame.
    v.fill(0.0)
    for k in cutlass.range_constexpr(3):
        v[k, k] = 1.0
    sweep, changed = cutlass.Int32(0), cutlass.Boolean(True)
    while sweep < 8 and changed:
        changed = cutlass.Boolean(False)
        for p in cutlass.range_constexpr(2):
            for q in cutlass.range_constexpr(p + 1, 3):
                a, b, g = f.element_type(0), f.element_type(0), f.element_type(0)
                for k in cutlass.range_constexpr(3):
                    a += f[k, p] * f[k, p]
                    b += f[k, q] * f[k, q]
                    g += f[k, p] * f[k, q]
                if abs(g) > tolerance * cute.math.sqrt(abs(a * b)):
                    u = (b - a) / (2.0 * g)
                    t = cute.math.copysign(1.0 / (abs(u) + cute.math.sqrt(1.0 + u * u)), u)
                    c = cute.math.rsqrt(1.0 + t * t)
                    s = t * c
                    for k in cutlass.range_constexpr(3):
                        x, y = f[k, p], f[k, q]
                        f[k, p], f[k, q] = x * c - y * s, x * s + y * c
                        x, y = v[k, p], v[k, q]
                        v[k, p], v[k, q] = x * c - y * s, x * s + y * c
                    changed = cutlass.Boolean(True)
        sweep += 1
    for j in cutlass.range_constexpr(3):
        stretch[j] = cute.math.sqrt(dot(f[None, j], f[None, j]))


@cute.jit
def block_sum(v, scratch, log_warps: cutlass.Constexpr = 3):
    """Sum one FP64 value per lane using one shared double per warp."""
    for k in cutlass.range_constexpr(5):
        v += cute.arch.shuffle_sync_down(v, 16 >> k)
    tid = cute.arch.thread_idx()[0]
    lane = tid % 32
    cute.arch.sync_threads()
    if lane == 0:
        scratch[tid // 32] = v
    cute.arch.sync_threads()
    v = scratch[lane] if lane < (1 << log_warps) else cutlass.Float64(0)
    for k in cutlass.range_constexpr(log_warps):
        v += cute.arch.shuffle_sync_down(v, (1 << (log_warps-1)) >> k)
    return cute.arch.shuffle_sync(v, 0)
