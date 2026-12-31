"""Pressure residual, preconditioning, and warp reductions."""

from cutlass.base_dsl.typing import Constexpr
from cutlass.cute import Boolean, Float32, Integer
from kCuteDSL.core import GMemRead, GMemReadWrite, common_kernel
from kCuteDSL.dsl import cute, cutlass
from kCuteDSL.types import F32, I32

from enjade.domains.fluid.pressure.components import PressureSum


@common_kernel
@cute.jit
def reduce_pressure(value: Float32, out: PressureSum, index: int | Integer) -> None:
    for level in cutlass.range_constexpr(5):
        value += cute.arch.shuffle_sync_down(value, 16 >> level)
    if cute.arch.thread_idx()[0] % 32 == 0 and value != 0.0:
        out[index] = value


@common_kernel
@cute.jit
def trial(
    faces: GMemRead[F32],
    cells: GMemReadWrite[F32],
    active: GMemRead[I32],
    warm: GMemRead[F32],
    count: int | Integer,
    nx: int | Integer,
    ny: int | Integer,
    tid: int | Integer,
    stride: int | Integer,
) -> Float32:
    total = cutlass.Float32(0)
    for k in cutlass.range(tid, count, stride):
        j = active.load(k)
        c = 6 * j
        p = warm.load(j) if cells.load(c + 5) != 0.0 else 0.0
        r = cells.load(c + 2)
        for a in cutlass.range_constexpr(3):
            d = (1, nx, nx * ny)[a]
            f = 27 * j + 9 * a + 4
            lo = warm.load(j - d) if cells.load(c - 6 * d + 5) != 0.0 else 0.0
            hi = warm.load(j + d) if cells.load(c + 6 * d + 5) != 0.0 else 0.0
            r -= faces.load(f) * (p - lo) + faces.load(f + 27 * d) * (p - hi)
        cells.store(r, c + 4)
        total += cells.load(c + 5) * r * r
    return total


@common_kernel
@cute.jit
def initialize(
    cells: GMemReadWrite[F32],
    active: GMemRead[I32],
    warm_views: tuple[GMemRead[F32], ...],
    count: int | Integer,
    tid: int | Integer,
    stride: int | Integer,
    accept: Boolean,
    warm_start: Constexpr[bool],
) -> None:
    for k in cutlass.range(tid, count, stride):
        j = active.load(k)
        c = 6 * j
        inv = cells.load(c + 5)
        pressure = cutlass.Float32(0)
        if cutlass.const_expr(warm_start):
            accept_active = accept
            if accept_active:
                pressure = warm_views[0].load(j) if inv != 0.0 else 0.0
                cells.store(cells.load(c + 4) if inv != 0.0 else 0.0, c + 2)
        cells.store(pressure, c + 1)
        cells.store(inv * cells.load(c + 2), c + 3)


@common_kernel
@cute.jit
def start_pcg(
    stats: GMemReadWrite[F32], accept: Boolean, poly: Constexpr[bool]
) -> None:
    if accept:
        stats.store(stats.load(6), 4)
    stats.store(0.0, 6)
    if cutlass.const_expr(poly):
        stats.store(0.0, 4)


@common_kernel
@cute.jit
def polynomial(
    faces: GMemRead[F32],
    cells: GMemReadWrite[F32],
    active: GMemRead[I32],
    count: int | Integer,
    nx: int | Integer,
    ny: int | Integer,
    tid: int | Integer,
    stride: int | Integer,
    first: Constexpr[bool],
) -> Float32:
    total = cutlass.Float32(0)
    for k in cutlass.range(tid, count, stride):
        j = active.load(k)
        c = 6 * j
        r = cutlass.Float32(0)
        for a in cutlass.range_constexpr(3):
            d = (1, nx, nx * ny)[a]
            lo, hi = (c - 6 * d, c + 6 * d)
            f = 27 * j + 9 * a + 4
            r += faces.load(f) * cells.load(lo + 5) * cells.load(lo + 2) + faces.load(
                f + 27 * d
            ) * cells.load(hi + 5) * cells.load(hi + 2)
        z = cells.load(c + 5) * (cells.load(c + 2) + 0.9 * r)
        cells.store(z, c + 4)
        if cutlass.const_expr(first):
            cells.store(z, c + 3)
        total += cells.load(c + 2) * z
    return total
