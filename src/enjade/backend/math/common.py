"""Original local numerical laws expressed with CuTe native operations.

Adapted from the attributed Newton expressions in numerics.cuh (Apache-2.0).
"""

from cutlass.base_dsl.typing import Constexpr
from cutlass.cute import Float, Float32, Float64, Int32, Integer, TensorSSA
from kCuteDSL.core import GMemRead, GMemReadWrite, common_kernel
from kCuteDSL.dsl import cute, cutlass
from kCuteDSL.types import F32, CuteTensorLike

from enjade.backend.math.spec import LocalTensor, RealLike


@common_kernel
@cute.jit
def packed_read(
    coefficients: GMemRead[F32] | GMemReadWrite[F32],
    reference: int | Integer,
    a: int | Integer,
    b: int | Integer,
) -> Float:
    row = b if (reference & 1) != 0 else a
    column = a if (reference & 1) != 0 else b
    low, high = min(a, b), max(a, b)
    offset = (
        low * 3 - low * (low + 1) // 2 + high
        if (reference & 2) != 0
        else row * 3 + column
    )
    return coefficients.load((reference >> 2) + offset)


@common_kernel
@cute.jit
def dot(a: CuteTensorLike | TensorSSA, b: CuteTensorLike | TensorSSA) -> Float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


@common_kernel
@cute.jit
def cofactor(
    matrix: CuteTensorLike, row: int | Integer, column: int | Integer
) -> Float:
    a, b, c, d = (row + 1) % 3, (row + 2) % 3, (column + 1) % 3, (column + 2) % 3
    return matrix[a, c] * matrix[b, d] - matrix[a, d] * matrix[b, c]


@common_kernel
@cute.jit
def determinant(a: CuteTensorLike) -> RealLike:
    return (
        a[0, 0] * (a[1, 1] * a[2, 2] - a[1, 2] * a[2, 1])
        - a[0, 1] * (a[1, 0] * a[2, 2] - a[1, 2] * a[2, 0])
        + a[0, 2] * (a[1, 0] * a[2, 1] - a[1, 1] * a[2, 0])
    )


@common_kernel
@cute.jit
def signed_floor(x: float | Float, floor: float | Float = 1e-06) -> float | Float:
    return cute.math.copysign(max(abs(x), floor), x)


@common_kernel
@cute.jit
def cross(
    a: CuteTensorLike | TensorSSA, b: CuteTensorLike | TensorSSA, out: CuteTensorLike
) -> None:
    for k in cutlass.range_constexpr(3):
        out[k] = a[(k + 1) % 3] * b[(k + 2) % 3] - a[(k + 2) % 3] * b[(k + 1) % 3]


@common_kernel
@cute.jit
def sym_index(i: int | Integer, j: int | Integer, d: int | Integer) -> int | Integer:
    a, b = min(i, j), max(i, j)
    return a * d - a * (a - 1) // 2 + b - a


@cute.extern(name="__nv_nextafterf", overloaded=False)
def nextafter(value: Float32, toward: Float32) -> Float32: ...


@cute.extern(name="__nv_ilogbf", overloaded=False)
def ilogbf(value: Float32) -> Int32: ...


@cute.extern(name="__nv_ldexpf", overloaded=False)
def ldexp(value: Float32, exponent: Int32) -> Float32: ...


@common_kernel
@cute.jit
def jacobi_columns(
    f: LocalTensor,
    v: LocalTensor,
    stretch: CuteTensorLike,
    tolerance: Constexpr[float] = 1e-07,
) -> None:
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
                    t = cute.math.copysign(
                        1.0 / (abs(u) + cute.math.sqrt(1.0 + u * u)), u
                    )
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


@common_kernel
@cute.jit
def block_sum(
    v: Float64, scratch: CuteTensorLike, log_warps: Constexpr[int] = 3
) -> Float64:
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
        v += cute.arch.shuffle_sync_down(v, (1 << (log_warps - 1)) >> k)
    return cute.arch.shuffle_sync(v, 0)


@common_kernel
@cute.jit
def eliminate_pair(
    a: float | Float,
    b: float | Float,
    r: float | Float,
    c: float | Float,
    d: float | Float,
    s: float | Float,
    jacobi: Constexpr[bool],
) -> float | Float:
    """Eliminate y from a*x-b*y<=r and c*y-d*x<=s, including d<0."""
    limit = cutlass.Float64(1)
    if cutlass.const_expr(jacobi):
        ac = a * c
        det = ac - b * d
        if det > 0:
            eps = 1.1920928955078125e-07
            limit = (c * r + b * s) / (det + ac * ((1.0 - eps) ** (-4) - 1.0))
    else:
        up = cute.math.RoundingMode.UP
        det = cute.math.fma(-b, d, c, rounding=cute.math.RoundingMode.DOWN)
        num = cute.math.fma(b, s, cute.math.mul(c, r, rounding=up), rounding=up)
        if det > 0 and num >= 0:
            limit = cute.math.div(num, det, rounding=up)
        else:
            limit = cutlass.Float64(float("inf"))
    return limit


@common_kernel
@cute.jit
def binary_bound(
    a: float | Float, b: float | Float, rhs: float | Float, parent_cap: float | Float
) -> Float:
    down = cute.math.RoundingMode.DOWN
    room = cute.math.fma(b, parent_cap, rhs, rounding=down)
    return cute.math.div(room, a, rounding=down)
