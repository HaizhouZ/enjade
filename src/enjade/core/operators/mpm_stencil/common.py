"""Shared trilinear stencils and conservative spatial bounds for MPM."""

from cutlass.base_dsl.typing import Constexpr
from cutlass.cute import Boolean, Float, Float32, Integer
from kCuteDSL.core import common_kernel
from kCuteDSL.dsl import cute, cutlass
from kCuteDSL.types import CuteTensorLike


@cute.extern(name="__nv_fdiv_rd", overloaded=False)
def div_down(x: Float32, y: Float32) -> Float32: ...


@common_kernel
@cute.jit
def grid_coords(
    idx: int | Integer, n: int | Integer, layered: Constexpr[bool]
) -> tuple[int | Integer, int | Integer, int | Integer, int | Integer]:
    physical = idx
    if cutlass.const_expr(layered):
        physical %= n * n * n
    return physical, physical // (n * n), idx // n % n, idx % n


@common_kernel
@cute.jit
def cell_node(cell: int | Integer, n: int | Integer) -> int | Integer:
    # Lower node of an (n-1)^3 cell in the n^3 velocity field.
    m = n - 1
    return (cell // (m * m) * n + cell // m % m) * n + cell % m


@common_kernel
@cute.jit
def stencil_node(
    base: int | Integer, n: int | Integer, lane: int | Integer
) -> int | Integer:
    return cell_node(base, n) + (lane // 9 * n + lane // 3 % 3) * n + lane % 3


@common_kernel
@cute.jit
def offset3(c: int | Integer, n: int | Integer) -> int | Integer:
    return ((c >> 2) * n + (cutlass.Int32(c >> 1) & 1)) * n + (c & 1)


@common_kernel
@cute.jit
def shape(r: CuteTensorLike, c: int | Integer) -> float | Float:
    return (
        (r[0] if (c & 4) != 0 else 1.0 - r[0])
        * (r[1] if (c & 2) != 0 else 1.0 - r[1])
        * (r[2] if (c & 1) != 0 else 1.0 - r[2])
    )


@common_kernel
@cute.jit
def lattice(
    x: CuteTensorLike,
    n: int | Integer,
    h: float | Float,
    shift: float | Float,
    r: CuteTensorLike,
) -> tuple[Integer, bool | Boolean]:
    base, valid = cutlass.Int32(0), cutlass.Boolean(True)
    for j in cutlass.range_constexpr(3):
        u = x[j] / h - shift
        valid = valid and u >= 0.0 and u < cutlass.Float32(n - 1)
        b = cutlass.Int32(u)
        base = base * n + b
        r[j] = u - cutlass.Float32(b)
    return base, valid


@common_kernel
@cute.jit
def lattice_pos(
    idx: int | Integer, n: int | Integer, h: float | Float, out: CuteTensorLike
) -> None:
    out[0] = h * cutlass.Float32(idx // (n * n))
    out[1] = h * cutlass.Float32(idx // n % n)
    out[2] = h * cutlass.Float32(idx % n)


@common_kernel
@cute.jit
def warp_sum(value: float | Float, lane: int | Integer) -> float | Float:
    for level in cutlass.range_constexpr(5):
        value += cute.arch.shuffle_sync(value, lane ^ (16 >> level))
    return value


@common_kernel
@cute.jit
def fluctuation(
    value: float | Float,
    lane: int | Integer,
    weight: float | Float,
    coord: CuteTensorLike,
) -> float | Float:
    # Orthogonal projection in the APIC mass metric. The constant and
    # three linear modes are mutually orthogonal on the tensor grid.
    value -= cute.arch.shuffle_sync(value, 13)
    fit = warp_sum(weight * value, lane)
    for k in cutlass.range_constexpr(3):
        fit += coord[k] * warp_sum(weight * coord[k] * value, lane)
    return value - fit
