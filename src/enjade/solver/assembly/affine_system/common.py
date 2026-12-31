"""Warp-local rigid-body factorization and contact partial sums."""

from cutlass.cute import Float32, Int32
from kCuteDSL.core import GMemRead, GMemWrite, SMemReadView, common_kernel
from kCuteDSL.dsl import cute, cutlass
from kCuteDSL.types import F32, I32

from enjade.solver.assembly.affine_system.components import AffineDiagnostic


@common_kernel
@cute.jit
def contact_partial(
    ranges: GMemRead[I32],
    partial: GMemRead[F32],
    owner: Int32,
    world: Int32,
    channel: Int32,
) -> Float32:
    value = cutlass.Float32(0)
    for at in cutlass.range(ranges.load(owner), ranges.load(owner + 1)):
        value += partial.load((world, at, channel))
    return value


@common_kernel
@cute.jit
def invert_body(
    factor: SMemReadView[F32],
    inverse: GMemWrite[F32],
    diagnostic: AffineDiagnostic,
    owner: Int32,
    world: Int32,
    lane: Int32,
) -> None:
    # Each of the first twelve lanes owns one lower-triangular factor row.
    row = cute.make_rmem_tensor(cute.make_layout((12,)), cutlass.Float32)
    solution = cute.make_rmem_tensor(cute.make_layout((12,)), cutlass.Float32)
    for column in cutlass.range_constexpr(12):
        row[column] = factor.load((lane, column)) if lane < 12 else 0.0
    for k in cutlass.range_constexpr(12):
        pivot = cute.arch.shuffle_sync(row[k], k)
        if lane == 0 and (pivot <= 0 or not cute.math.isfinite(pivot)):
            diagnostic.mark(cutlass.Int32(0), cutlass.Int32(1))
        diagonal = cute.math.sqrt(max(pivot, 1e-30))
        if lane == k:
            row[k] = diagonal
        if lane > k and lane < 12:
            row[k] /= diagonal
        for column in cutlass.range_constexpr(k + 1, 12):
            other = cute.arch.shuffle_sync(row[k], column)
            if lane >= column and lane < 12:
                row[column] -= row[k] * other
    # One lane computes one column of the inverse lower-triangular factor.
    for j in cutlass.range_constexpr(12):
        value = cutlass.Float32(j == lane)
        for k in cutlass.range_constexpr(j):
            value -= cute.arch.shuffle_sync(row[k], j) * solution[k]
        solution[j] = value / cute.arch.shuffle_sync(row[j], j)
    for tile in cutlass.range_constexpr(5):
        entry = 32 * tile + lane
        output_row, output_column = entry // 12, entry % 12
        value = cutlass.Float32(0)
        for k in cutlass.range_constexpr(12):
            left = cute.arch.shuffle_sync(solution[k], output_row)
            right = cute.arch.shuffle_sync(solution[k], output_column)
            value += left * right
        if entry < 144:
            inverse.store(value, (owner, output_row, output_column, world))


@common_kernel
@cute.jit
def strain_entry(mode: Int32, row: Int32, column: Int32) -> Float32:
    value = cutlass.Float32(0)
    if mode < 3:
        value = cutlass.Float32(row == mode and column == mode)
    else:
        a, b = cutlass.Int32(0), cutlass.Int32(2)
        if mode == 5:
            a = cutlass.Int32(1)
        if mode == 3:
            b = cutlass.Int32(1)
        value = 0.7071067811865476 * cutlass.Float32(
            (row == a and column == b) or (row == b and column == a)
        )
    return value
