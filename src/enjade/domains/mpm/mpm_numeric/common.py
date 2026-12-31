"""Numeric assembly of compact MPM/FEM/rigid blocks."""

from cutlass.base_dsl.typing import Constexpr
from cutlass.cute import Int32, Integer
from kCuteDSL.core import GMemRead, GMemReadWrite, GMemWrite, common_kernel
from kCuteDSL.dsl import cute, cutlass
from kCuteDSL.types import F32, I32

from enjade.backend.views.common import local_arrays
from enjade.core.operators.blocks.common import (
    body_coefficient,
    find_column,
    material_pair_sum,
)
from enjade.domains.mpm.mpm_state.common import geometry_row


@common_kernel
@cute.jit
def numeric_block(
    width: Constexpr[int],
    reinforced: Constexpr[bool],
    body_diagonal_views: tuple[GMemRead[F32], ...],
    mass_matrix_views: tuple[GMemRead[F32], ...],
    body_mode: GMemRead[I32],
    body_partial_views: tuple[GMemRead[F32], ...],
    body_ranges: GMemRead[I32],
    coefficients: GMemReadWrite[F32],
    factors: GMemRead[F32],
    inverse: GMemReadWrite[F32],
    metadata: GMemReadWrite[I32],
    rows: GMemRead[I32],
    layout: GMemRead[I32],
    joint_cross: GMemRead[F32],
    joint_entries: GMemRead[I32],
    joint_ids: GMemRead[I32],
    joint_offsets: GMemRead[I32],
    joint_partial: GMemRead[F32],
    pairs: GMemRead[I32],
    pair_rows: GMemRead[I32],
    contributions: GMemRead[I32],
    sources: GMemRead[I32],
    tri_count: Int32,
    row: int | Integer,
    vertex: int | Integer,
    at: Int32,
    column: Int32,
    grid_count: Int32,
    id_count: Int32,
    diagnostic_flag: GMemWrite[I32],
    status_flag: GMemWrite[I32],
) -> None:
    h = cute.make_rmem_tensor(
        cute.make_ordered_layout((3, 3), order=(1, 0)), cutlass.Float32
    )
    for a in cutlass.range_constexpr(3):
        for b in cutlass.range_constexpr(3):
            h[a, b] = cutlass.Float32(0)
    if layout.load(0) <= row < layout.load(1):
        if row == column:
            for a in cutlass.range_constexpr(3):
                for b in cutlass.range_constexpr(3):
                    h[a, b] = inverse.load((3 * row + a, 3 + b))
        elif column < cutlass.Int32(layout.load(1)):
            peer = geometry_row(layout, grid_count, id_count, column)
            end = pair_rows.load((vertex, 1))
            task = find_column(pairs, pair_rows.load((vertex, 0)), end, peer, 1)
            if task < end:
                peer_active = pairs.load((task, 1)) == peer
                if peer_active:
                    material_pair_sum(
                        factors,
                        contributions,
                        sources,
                        task,
                        h,
                        tri_count,
                        True,
                        reinforced,
                        0,
                        1,
                    )
    elif row >= layout.load(1):
        if cutlass.const_expr(width == 12):
            i, j = (row - layout.load(1), column - layout.load(1))
            if i // 4 == j // 4:
                for a in cutlass.range_constexpr(3):
                    for b in cutlass.range_constexpr(3):
                        h[a, b] = body_diagonal_views[0].load(
                            (0, i // 4, i % 4, j % 4, a, b)
                        )
        else:
            i, j = (row - layout.load(1), column - layout.load(1))
            (result,) = local_arrays(1, (1,))
            for a in cutlass.range_constexpr(3):
                for b in cutlass.range_constexpr(3):
                    body_coefficient(
                        body_mode,
                        mass_matrix_views[0],
                        body_ranges,
                        body_partial_views[0],
                        joint_offsets,
                        joint_partial,
                        joint_entries,
                        joint_ids,
                        joint_cross,
                        i // 2,
                        3 * (i % 2) + a,
                        j // 2,
                        3 * (j % 2) + b,
                        result,
                    )
                    h[a, b] = result[0]
    for a in cutlass.range_constexpr(3):
        for b in cutlass.range_constexpr(3):
            coefficients.store(h[a, b], 9 * at + 3 * a + b)
    if column != row:
        reverse = find_column(
            metadata,
            cutlass.Int32(rows.load(4 * column)),
            cutlass.Int32(rows.load(4 * column + 1)),
            row,
        )
        found = cutlass.Boolean(False)
        if reverse < cutlass.Int32(rows.load(4 * column + 1)):
            found = metadata.load((reverse, 0)) == row
        if found:
            metadata.store(9 * at << 2 | 1, (reverse, 1))
        else:
            status_flag.store(cutlass.Int32(2048), 0)
            diagnostic_flag.store(cutlass.Int32(1), 0)
