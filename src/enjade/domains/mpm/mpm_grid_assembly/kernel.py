"""Multi-stage MPM grid topology and material assembly."""

from __future__ import annotations

from cutlass.base_dsl.typing import Constexpr
from cutlass.cute import Float32, Int32, Int64, Integer
from kCuteDSL.aot import AotSpec, SymbolicTensorSpec, SymDim, aot_kernel, variants
from kCuteDSL.core import (
    CuteKernel,
    GMemRead,
    GMemReadWrite,
    GMemWrite,
    LaunchConfig,
    common_kernel,
)
from kCuteDSL.dsl import cute, cutlass
from kCuteDSL.types import F32, I32, U32, CuteStreamLike, CuteTensorLike

from enjade.backend.device.components import AtomicFlags
from enjade.backend.device.spec import Addressable
from enjade.backend.math.common import cofactor, dot
from enjade.backend.views.common import local_arrays
from enjade.core.fields.spec import Field
from enjade.core.operators.mpm_stencil.common import grid_coords, offset3
from enjade.domains.mpm.mpm_constitutive.common import norm2
from enjade.domains.mpm.mpm_grid_assembly.components import BitsOr, VectorAdd
from enjade.domains.mpm.mpm_grid_assembly.spec import GridAssemblySpec


@common_kernel
@cute.jit
def _support(
    g_workers: Int32,
    g_n: Int32,
    g_cap: Int32,
    g_total: Int32,
    g_width: Int32,
    g_grid_only: Int32,
    g_sparse: Int32,
    g_h: Float32,
    g_dt: Float32,
    g_ids: GMemRead[I32],
    g_mapping: GMemRead[I32],
    g_layout: GMemRead[I32],
    g_ints: GMemRead[I32],
    g_status: GMemReadWrite[I32],
    g_diagnostic: GMemReadWrite[I32],
    g_rows: GMemReadWrite[I32],
    g_meta: GMemReadWrite[I32],
    g_coeff: GMemReadWrite[F32],
    g_scalars: GMemRead[F32],
    g_param: GMemRead[F32],
    g_centers: GMemReadWrite[F32],
    g_pos: GMemRead[F32],
    g_grid_v: GMemRead[F32],
    g_inv: GMemReadWrite[F32],
    g_rhs: GMemReadWrite[F32],
    g_bulk: GMemReadWrite[F32],
    g_cells: GMemReadWrite[I32],
    g_tangent: GMemReadWrite[F32],
    g_control: GMemRead[I32],
    g_slots: GMemRead[I32],
    g_mapped: GMemRead[I32],
    g_inputs: GMemRead[F32],
    g_contact_cap: Int32,
    g_stride: Int32,
    g_embedded: Int32,
    g_planes: Int32,
    g_plane_pitch: Int32,
    g_words: Int32,
    g_bits: GMemReadWrite[U32],
    g_active: GMemRead[I32],
    g_fem_rows: GMemRead[I32],
    g_fem_cols: GMemRead[I32],
    g_degrees: GMemReadWrite[I32],
    g_packed: Int32,
    g_entries: Int32,
    g_scan: GMemRead[I32],
    mapping_count: Int32,
    status_flag: GMemWrite[I32],
    diagnostic_flag: GMemWrite[I32],
    rhs_add: GMemWrite[F32],
    inv_add: GMemWrite[F32],
    bits_or: GMemWrite[U32],
    row: int | Integer,
) -> tuple[Int64, int | Integer]:
    base = cutlass.Int64(row) * g_words
    words = (g_layout.load(2) + 31) // 32
    if g_packed != 0:
        if row < g_layout.load(0):
            base = cutlass.Int64(row) * g_packed
            words = g_packed
        else:
            base = (
                cutlass.Int64(g_cap) * g_packed
                + cutlass.Int64(row - g_layout.load(0)) * g_words
            )
    return (base, words)


@common_kernel
@cute.jit
def _mark(
    g_workers: Int32,
    g_n: Int32,
    g_cap: Int32,
    g_total: Int32,
    g_width: Int32,
    g_grid_only: Int32,
    g_sparse: Int32,
    g_h: Float32,
    g_dt: Float32,
    g_ids: GMemRead[I32],
    g_mapping: GMemRead[I32],
    g_layout: GMemRead[I32],
    g_ints: GMemRead[I32],
    g_status: GMemReadWrite[I32],
    g_diagnostic: GMemReadWrite[I32],
    g_rows: GMemReadWrite[I32],
    g_meta: GMemReadWrite[I32],
    g_coeff: GMemReadWrite[F32],
    g_scalars: GMemRead[F32],
    g_param: GMemRead[F32],
    g_centers: GMemReadWrite[F32],
    g_pos: GMemRead[F32],
    g_grid_v: GMemRead[F32],
    g_inv: GMemReadWrite[F32],
    g_rhs: GMemReadWrite[F32],
    g_bulk: GMemReadWrite[F32],
    g_cells: GMemReadWrite[I32],
    g_tangent: GMemReadWrite[F32],
    g_control: GMemRead[I32],
    g_slots: GMemRead[I32],
    g_mapped: GMemRead[I32],
    g_inputs: GMemRead[F32],
    g_contact_cap: Int32,
    g_stride: Int32,
    g_embedded: Int32,
    g_planes: Int32,
    g_plane_pitch: Int32,
    g_words: Int32,
    g_bits: GMemReadWrite[U32],
    g_active: GMemRead[I32],
    g_fem_rows: GMemRead[I32],
    g_fem_cols: GMemRead[I32],
    g_degrees: GMemReadWrite[I32],
    g_packed: Int32,
    g_entries: Int32,
    g_scan: GMemRead[I32],
    mapping_count: Int32,
    status_flag: GMemWrite[I32],
    diagnostic_flag: GMemWrite[I32],
    rhs_add: GMemWrite[F32],
    inv_add: GMemWrite[F32],
    bits_or: GMemWrite[U32],
    row: int | Integer,
    col: int | Integer,
) -> None:
    if row >= 0 and col >= 0:
        if row >= g_layout.load(2) or col >= g_layout.load(2):
            status_flag.store(cutlass.Int32(2048), 0)
        else:
            if g_packed != 0 and row < g_layout.load(0):
                if col < g_layout.load(0):
                    x0, x1 = (g_ids.load(row), g_ids.load(col))
                    diff = (x1 if x1 >= 0 else -2 - x1) - (x0 if x0 >= 0 else -2 - x0)
                    x = cutlass.Int32(diff > g_n + 1) - cutlass.Int32(diff < -g_n - 1)
                    diff -= x * g_n * g_n
                    y = cutlass.Int32(diff > 1) - cutlass.Int32(diff < -1)
                    z = diff - y * g_n
                    col = (
                        13 + 9 * x + 3 * y + z + 32 * cutlass.Int32(x1 < 0)
                        if abs(z) <= 1
                        else -1
                    )
                else:
                    col = (
                        (64 if mapping_count > g_n * g_n * g_n else 27)
                        + col
                        - g_layout.load(0)
                    )
            if col < 0:
                status_flag.store(cutlass.Int32(2048), 0)
            else:
                base, _ = _support(
                    g_workers,
                    g_n,
                    g_cap,
                    g_total,
                    g_width,
                    g_grid_only,
                    g_sparse,
                    g_h,
                    g_dt,
                    g_ids,
                    g_mapping,
                    g_layout,
                    g_ints,
                    g_status,
                    g_diagnostic,
                    g_rows,
                    g_meta,
                    g_coeff,
                    g_scalars,
                    g_param,
                    g_centers,
                    g_pos,
                    g_grid_v,
                    g_inv,
                    g_rhs,
                    g_bulk,
                    g_cells,
                    g_tangent,
                    g_control,
                    g_slots,
                    g_mapped,
                    g_inputs,
                    g_contact_cap,
                    g_stride,
                    g_embedded,
                    g_planes,
                    g_plane_pitch,
                    g_words,
                    g_bits,
                    g_active,
                    g_fem_rows,
                    g_fem_cols,
                    g_degrees,
                    g_packed,
                    g_entries,
                    g_scan,
                    mapping_count,
                    status_flag,
                    diagnostic_flag,
                    rhs_add,
                    inv_add,
                    bits_or,
                    row,
                )
                bits_or.store(cutlass.Uint32(1) << (col & 31), 0 + base + (col >> 5))


@common_kernel
@cute.jit
def _mark_support(
    g_workers: Int32,
    g_n: Int32,
    g_cap: Int32,
    g_total: Int32,
    g_width: Int32,
    g_grid_only: Int32,
    g_sparse: Int32,
    g_h: Float32,
    g_dt: Float32,
    g_ids: GMemRead[I32],
    g_mapping: GMemRead[I32],
    g_layout: GMemRead[I32],
    g_ints: GMemRead[I32],
    g_status: GMemReadWrite[I32],
    g_diagnostic: GMemReadWrite[I32],
    g_rows: GMemReadWrite[I32],
    g_meta: GMemReadWrite[I32],
    g_coeff: GMemReadWrite[F32],
    g_scalars: GMemRead[F32],
    g_param: GMemRead[F32],
    g_centers: GMemReadWrite[F32],
    g_pos: GMemRead[F32],
    g_grid_v: GMemRead[F32],
    g_inv: GMemReadWrite[F32],
    g_rhs: GMemReadWrite[F32],
    g_bulk: GMemReadWrite[F32],
    g_cells: GMemReadWrite[I32],
    g_tangent: GMemReadWrite[F32],
    g_control: GMemRead[I32],
    g_slots: GMemRead[I32],
    g_mapped: GMemRead[I32],
    g_inputs: GMemRead[F32],
    g_contact_cap: Int32,
    g_stride: Int32,
    g_embedded: Int32,
    g_planes: Int32,
    g_plane_pitch: Int32,
    g_words: Int32,
    g_bits: GMemReadWrite[U32],
    g_active: GMemRead[I32],
    g_fem_rows: GMemRead[I32],
    g_fem_cols: GMemRead[I32],
    g_degrees: GMemReadWrite[I32],
    g_packed: Int32,
    g_entries: Int32,
    g_scan: GMemRead[I32],
    mapping_count: Int32,
    status_flag: GMemWrite[I32],
    diagnostic_flag: GMemWrite[I32],
    rhs_add: GMemWrite[F32],
    inv_add: GMemWrite[F32],
    bits_or: GMemWrite[U32],
    tid: int | Integer,
    step: int | Integer,
) -> None:
    lane = tid % 32
    grid, soft, end = (g_layout.load(0), g_layout.load(1), g_layout.load(2))
    first = g_cap + g_embedded
    rigid = first + soft - grid
    if g_planes > 0:
        for p in cutlass.range(tid, g_embedded, step):
            live = cutlass.Boolean(False)
            for j in cutlass.range(g_planes):
                live = live or g_active.load(j * g_plane_pitch + g_cap + p) != 0
            if live:
                for k in cutlass.range_constexpr(4):
                    for m in cutlass.range_constexpr(4):
                        if cutlass.const_expr(k != m):
                            _mark(
                                g_workers,
                                g_n,
                                g_cap,
                                g_total,
                                g_width,
                                g_grid_only,
                                g_sparse,
                                g_h,
                                g_dt,
                                g_ids,
                                g_mapping,
                                g_layout,
                                g_ints,
                                g_status,
                                g_diagnostic,
                                g_rows,
                                g_meta,
                                g_coeff,
                                g_scalars,
                                g_param,
                                g_centers,
                                g_pos,
                                g_grid_v,
                                g_inv,
                                g_rhs,
                                g_bulk,
                                g_cells,
                                g_tangent,
                                g_control,
                                g_slots,
                                g_mapped,
                                g_inputs,
                                g_contact_cap,
                                g_stride,
                                g_embedded,
                                g_planes,
                                g_plane_pitch,
                                g_words,
                                g_bits,
                                g_active,
                                g_fem_rows,
                                g_fem_cols,
                                g_degrees,
                                g_packed,
                                g_entries,
                                g_scan,
                                mapping_count,
                                status_flag,
                                diagnostic_flag,
                                rhs_add,
                                inv_add,
                                bits_or,
                                g_mapped.load(4 * p + k),
                                g_mapped.load(4 * p + m),
                            )
    for row in cutlass.range(grid + tid // 32, end, step // 32):
        if row < soft:
            v = first + row - grid
            for k in cutlass.range(
                g_fem_rows.load((v, 0)) + lane, g_fem_rows.load((v, 1)), 32
            ):
                _mark(
                    g_workers,
                    g_n,
                    g_cap,
                    g_total,
                    g_width,
                    g_grid_only,
                    g_sparse,
                    g_h,
                    g_dt,
                    g_ids,
                    g_mapping,
                    g_layout,
                    g_ints,
                    g_status,
                    g_diagnostic,
                    g_rows,
                    g_meta,
                    g_coeff,
                    g_scalars,
                    g_param,
                    g_centers,
                    g_pos,
                    g_grid_v,
                    g_inv,
                    g_rhs,
                    g_bulk,
                    g_cells,
                    g_tangent,
                    g_control,
                    g_slots,
                    g_mapped,
                    g_inputs,
                    g_contact_cap,
                    g_stride,
                    g_embedded,
                    g_planes,
                    g_plane_pitch,
                    g_words,
                    g_bits,
                    g_active,
                    g_fem_rows,
                    g_fem_cols,
                    g_degrees,
                    g_packed,
                    g_entries,
                    g_scan,
                    mapping_count,
                    status_flag,
                    diagnostic_flag,
                    rhs_add,
                    inv_add,
                    bits_or,
                    row,
                    grid + g_fem_cols.load(k) - first,
                )
        else:
            for c in cutlass.range(soft + lane, end, 32):
                _mark(
                    g_workers,
                    g_n,
                    g_cap,
                    g_total,
                    g_width,
                    g_grid_only,
                    g_sparse,
                    g_h,
                    g_dt,
                    g_ids,
                    g_mapping,
                    g_layout,
                    g_ints,
                    g_status,
                    g_diagnostic,
                    g_rows,
                    g_meta,
                    g_coeff,
                    g_scalars,
                    g_param,
                    g_centers,
                    g_pos,
                    g_grid_v,
                    g_inv,
                    g_rhs,
                    g_bulk,
                    g_cells,
                    g_tangent,
                    g_control,
                    g_slots,
                    g_mapped,
                    g_inputs,
                    g_contact_cap,
                    g_stride,
                    g_embedded,
                    g_planes,
                    g_plane_pitch,
                    g_words,
                    g_bits,
                    g_active,
                    g_fem_rows,
                    g_fem_cols,
                    g_degrees,
                    g_packed,
                    g_entries,
                    g_scan,
                    mapping_count,
                    status_flag,
                    diagnostic_flag,
                    rhs_add,
                    inv_add,
                    bits_or,
                    row,
                    c,
                )
    for j in cutlass.range(
        tid // 32, min(g_control.load(1), g_contact_cap), step // 32
    ):
        slot = g_slots.load(j)
        if slot >= 0:
            v = g_inputs.load(slot * g_stride + lane % 16 // 4).bitcast(cutlass.Int32)
            part, idx = (lane % 4, cutlass.Int32(-1))
            if v >= rigid:
                if part < g_width // 3:
                    idx = (
                        soft
                        + g_width // 3 * g_ints.load(g_ints.load(Field.vertex_body) + v)
                        + part
                    )
            elif v >= first:
                if part == 0:
                    idx = grid + v - first
            elif v >= g_cap:
                idx = g_mapped.load(4 * (v - g_cap) + part)
            for k in cutlass.range_constexpr(8):
                col = cute.arch.shuffle_sync(idx, 8 * (lane // 16) + k)
                if idx != col and (idx < soft or col < soft):
                    _mark(
                        g_workers,
                        g_n,
                        g_cap,
                        g_total,
                        g_width,
                        g_grid_only,
                        g_sparse,
                        g_h,
                        g_dt,
                        g_ids,
                        g_mapping,
                        g_layout,
                        g_ints,
                        g_status,
                        g_diagnostic,
                        g_rows,
                        g_meta,
                        g_coeff,
                        g_scalars,
                        g_param,
                        g_centers,
                        g_pos,
                        g_grid_v,
                        g_inv,
                        g_rhs,
                        g_bulk,
                        g_cells,
                        g_tangent,
                        g_control,
                        g_slots,
                        g_mapped,
                        g_inputs,
                        g_contact_cap,
                        g_stride,
                        g_embedded,
                        g_planes,
                        g_plane_pitch,
                        g_words,
                        g_bits,
                        g_active,
                        g_fem_rows,
                        g_fem_cols,
                        g_degrees,
                        g_packed,
                        g_entries,
                        g_scan,
                        mapping_count,
                        status_flag,
                        diagnostic_flag,
                        rhs_add,
                        inv_add,
                        bits_or,
                        idx,
                        col,
                    )


@common_kernel
@cute.jit
def _compact(
    g_workers: Int32,
    g_n: Int32,
    g_cap: Int32,
    g_total: Int32,
    g_width: Int32,
    g_grid_only: Int32,
    g_sparse: Int32,
    g_h: Float32,
    g_dt: Float32,
    g_ids: GMemRead[I32],
    g_mapping: GMemRead[I32],
    g_layout: GMemRead[I32],
    g_ints: GMemRead[I32],
    g_status: GMemReadWrite[I32],
    g_diagnostic: GMemReadWrite[I32],
    g_rows: GMemReadWrite[I32],
    g_meta: GMemReadWrite[I32],
    g_coeff: GMemReadWrite[F32],
    g_scalars: GMemRead[F32],
    g_param: GMemRead[F32],
    g_centers: GMemReadWrite[F32],
    g_pos: GMemRead[F32],
    g_grid_v: GMemRead[F32],
    g_inv: GMemReadWrite[F32],
    g_rhs: GMemReadWrite[F32],
    g_bulk: GMemReadWrite[F32],
    g_cells: GMemReadWrite[I32],
    g_tangent: GMemReadWrite[F32],
    g_control: GMemRead[I32],
    g_slots: GMemRead[I32],
    g_mapped: GMemRead[I32],
    g_inputs: GMemRead[F32],
    g_contact_cap: Int32,
    g_stride: Int32,
    g_embedded: Int32,
    g_planes: Int32,
    g_plane_pitch: Int32,
    g_words: Int32,
    g_bits: GMemReadWrite[U32],
    g_active: GMemRead[I32],
    g_fem_rows: GMemRead[I32],
    g_fem_cols: GMemRead[I32],
    g_degrees: GMemReadWrite[I32],
    g_packed: Int32,
    g_entries: Int32,
    g_scan: GMemRead[I32],
    mapping_count: Int32,
    status_flag: GMemWrite[I32],
    diagnostic_flag: GMemWrite[I32],
    rhs_add: GMemWrite[F32],
    inv_add: GMemWrite[F32],
    bits_or: GMemWrite[U32],
    tid: int | Integer,
    step: int | Integer,
) -> None:
    n, grid, lane = (g_layout.load(2), g_layout.load(0), tid % 32)
    if g_scan.load(n) > g_entries:
        if tid == 0:
            diagnostic_flag.store(cutlass.Int32(1), 0)
            status_flag.store(cutlass.Int32(1024), 0)
    else:
        for row in cutlass.range(tid // 32, n, step // 32):
            at, end = (g_scan.load(row), g_scan.load(row + 1))
            if lane == 0:
                g_rows.store(at, 4 * row)
                g_rows.store(end, 4 * row + 1)
                g_rows.store(end - at, 4 * row + 2)
                g_rows.store(0, 4 * row + 3)
            base, words = _support(
                g_workers,
                g_n,
                g_cap,
                g_total,
                g_width,
                g_grid_only,
                g_sparse,
                g_h,
                g_dt,
                g_ids,
                g_mapping,
                g_layout,
                g_ints,
                g_status,
                g_diagnostic,
                g_rows,
                g_meta,
                g_coeff,
                g_scalars,
                g_param,
                g_centers,
                g_pos,
                g_grid_v,
                g_inv,
                g_rhs,
                g_bulk,
                g_cells,
                g_tangent,
                g_control,
                g_slots,
                g_mapped,
                g_inputs,
                g_contact_cap,
                g_stride,
                g_embedded,
                g_planes,
                g_plane_pitch,
                g_words,
                g_bits,
                g_active,
                g_fem_rows,
                g_fem_cols,
                g_degrees,
                g_packed,
                g_entries,
                g_scan,
                mapping_count,
                status_flag,
                diagnostic_flag,
                rhs_add,
                inv_add,
                bits_or,
                row,
            )
            if g_packed != 0 and row < grid:
                for j in cutlass.range(g_packed):
                    mask = g_bits.load(base + j)
                    bit = cutlass.Uint32(1) << lane
                    volume = g_n * g_n * g_n
                    span = (
                        cutlass.Int32(64)
                        if mapping_count > volume
                        else cutlass.Int32(27)
                    )
                    col = n
                    if mask & bit != 0:
                        k = 32 * j + lane
                        col = grid + k - span
                        if k < span:
                            origin = g_ids.load(row)
                            if origin < 0:
                                origin = -2 - origin
                            offset = (
                                ((lane // 9 - 1) * g_n + lane // 3 % 3 - 1) * g_n
                                + lane % 3
                                - 1
                            )
                            col = g_mapping.load(origin + offset)
                            if j == 1 and col >= 0:
                                col = g_mapping.load(mapping_count - g_cap + col)
                    rank = cutlass.Int32(cute.arch.popc(mask & bit - cutlass.Uint32(1)))
                    if span == 64 and j == 1:
                        rank = cutlass.Int32(0)
                        for other in cutlass.range(27):
                            rank += cutlass.Int32(
                                cute.arch.shuffle_sync(col, other) < col
                            )
                    if mask & bit != 0:
                        idx = at + rank
                        if col < 0 or col >= n:
                            status_flag.store(cutlass.Int32(2048), 0)
                        else:
                            g_meta.store(col, 2 * idx)
                            g_meta.store(36 * idx, 2 * idx + 1)
                    at += cutlass.Int32(cute.arch.popc(mask))
            else:
                for j in cutlass.range(0, words, 32):
                    mask = cutlass.Uint32(0)
                    if j + lane < words:
                        mask = g_bits.load(base + j + lane)
                    count = cutlass.Int32(cute.arch.popc(mask))
                    total = count
                    for k in cutlass.range_constexpr(5):
                        u = cute.arch.shuffle_sync_up(total, 1 << k, mask_and_clamp=0)
                        if lane >= 1 << k:
                            total += u
                    idx = at + total - count
                    at += cute.arch.shuffle_sync(total, 31)
                    while mask != 0:
                        bit = cutlass.Int32(
                            31 - cute.arch.clz(mask & cutlass.Uint32(0) - mask)
                        )
                        g_meta.store((j + lane) * 32 + bit, 2 * idx)
                        g_meta.store(36 * idx, 2 * idx + 1)
                        mask &= mask - cutlass.Uint32(1)
                        idx += 1


@common_kernel
@cute.jit
def _topology(
    g_workers: Int32,
    g_n: Int32,
    g_cap: Int32,
    g_total: Int32,
    g_width: Int32,
    g_grid_only: Int32,
    g_sparse: Int32,
    g_h: Float32,
    g_dt: Float32,
    g_ids: GMemRead[I32],
    g_mapping: GMemRead[I32],
    g_layout: GMemRead[I32],
    g_ints: GMemRead[I32],
    g_status: GMemReadWrite[I32],
    g_diagnostic: GMemReadWrite[I32],
    g_rows: GMemReadWrite[I32],
    g_meta: GMemReadWrite[I32],
    g_coeff: GMemReadWrite[F32],
    g_scalars: GMemRead[F32],
    g_param: GMemRead[F32],
    g_centers: GMemReadWrite[F32],
    g_pos: GMemRead[F32],
    g_grid_v: GMemRead[F32],
    g_inv: GMemReadWrite[F32],
    g_rhs: GMemReadWrite[F32],
    g_bulk: GMemReadWrite[F32],
    g_cells: GMemReadWrite[I32],
    g_tangent: GMemReadWrite[F32],
    g_control: GMemRead[I32],
    g_slots: GMemRead[I32],
    g_mapped: GMemRead[I32],
    g_inputs: GMemRead[F32],
    g_contact_cap: Int32,
    g_stride: Int32,
    g_embedded: Int32,
    g_planes: Int32,
    g_plane_pitch: Int32,
    g_words: Int32,
    g_bits: GMemReadWrite[U32],
    g_active: GMemRead[I32],
    g_fem_rows: GMemRead[I32],
    g_fem_cols: GMemRead[I32],
    g_degrees: GMemReadWrite[I32],
    g_packed: Int32,
    g_entries: Int32,
    g_scan: GMemRead[I32],
    mapping_count: Int32,
    status_flag: GMemWrite[I32],
    diagnostic_flag: GMemWrite[I32],
    rhs_add: GMemWrite[F32],
    inv_add: GMemWrite[F32],
    bits_or: GMemWrite[U32],
    layered: Constexpr[bool],
    i: int | Integer,
) -> None:
    idx, n, m = (g_ids.load(i), g_n, g_n - 1)
    _, x, y, z = grid_coords(idx, n, layered)
    c = cutlass.Int32(-1)
    for k in cutlass.range_constexpr(8):
        g_cells.store(0, 9 * i + 1 + k)
    if idx >= 0 and x < m and (y < m) and (z < m):
        cell = i if cutlass.const_expr(layered) else (x * m + y) * m + z
        if g_centers.load(cell * 23 + 1) > 0.0:
            c = cell
            for k in cutlass.range_constexpr(8):
                v = g_mapping.load(idx + offset3(k, n))
                g_cells.store(v, 9 * i + 1 + k)
                if v < 0:
                    c = -1
                    status_flag.store(cutlass.Int32(512), 0)
    g_cells.store(c, 9 * i)
    if g_grid_only != 0 and g_sparse != 0:
        end = 14 * i
        for k in cutlass.range(13, 27):
            u, v, w = (x + k // 9 - 1, y + k // 3 % 3 - 1, z + k % 3 - 1)
            if u < n and v >= 0 and (v < n) and (w >= 0) and (w < n):
                col = g_mapping.load((u * n + v) * n + w)
                if col >= 0:
                    g_meta.store(col, 2 * end)
                    g_meta.store(36 * end, 2 * end + 1)
                    end += 1
        g_rows.store(14 * i, 4 * i)
        g_rows.store(end, 4 * i + 1)


@common_kernel
@cute.jit
def _stable_tangent(
    g_workers: Int32,
    g_n: Int32,
    g_cap: Int32,
    g_total: Int32,
    g_width: Int32,
    g_grid_only: Int32,
    g_sparse: Int32,
    g_h: Float32,
    g_dt: Float32,
    g_ids: GMemRead[I32],
    g_mapping: GMemRead[I32],
    g_layout: GMemRead[I32],
    g_ints: GMemRead[I32],
    g_status: GMemReadWrite[I32],
    g_diagnostic: GMemReadWrite[I32],
    g_rows: GMemReadWrite[I32],
    g_meta: GMemReadWrite[I32],
    g_coeff: GMemReadWrite[F32],
    g_scalars: GMemRead[F32],
    g_param: GMemRead[F32],
    g_centers: GMemReadWrite[F32],
    g_pos: GMemRead[F32],
    g_grid_v: GMemRead[F32],
    g_inv: GMemReadWrite[F32],
    g_rhs: GMemReadWrite[F32],
    g_bulk: GMemReadWrite[F32],
    g_cells: GMemReadWrite[I32],
    g_tangent: GMemReadWrite[F32],
    g_control: GMemRead[I32],
    g_slots: GMemRead[I32],
    g_mapped: GMemRead[I32],
    g_inputs: GMemRead[F32],
    g_contact_cap: Int32,
    g_stride: Int32,
    g_embedded: Int32,
    g_planes: Int32,
    g_plane_pitch: Int32,
    g_words: Int32,
    g_bits: GMemReadWrite[U32],
    g_active: GMemRead[I32],
    g_fem_rows: GMemRead[I32],
    g_fem_cols: GMemRead[I32],
    g_degrees: GMemReadWrite[I32],
    g_packed: Int32,
    g_entries: Int32,
    g_scan: GMemRead[I32],
    mapping_count: Int32,
    status_flag: GMemWrite[I32],
    diagnostic_flag: GMemWrite[I32],
    rhs_add: GMemWrite[F32],
    inv_add: GMemWrite[F32],
    bits_or: GMemWrite[U32],
    i: int | Integer,
    cell: int | Integer,
) -> None:
    scale = 0.25 / g_h
    mu, bulk = (g_param.load(0), g_param.load(0) + g_param.load(1))
    grad, shear, volume, stress = local_arrays(4, (3, 3))
    grad.fill(0.0)
    old = g_ints.load(Field.old_q)
    lo, hi = (old + 3 * g_cells.load(9 * i + 1), old + 3 * g_cells.load(9 * i + 8))
    for k in cutlass.range_constexpr(4):
        left = 3 * g_cells.load(9 * i + k + 1)
        right = 3 * g_cells.load(9 * i + 8 - k)
        for j in cutlass.range_constexpr(3):
            diff = g_pos.load(left + j) - g_pos.load(right + j)
            for b in cutlass.range_constexpr(3):
                grad[j, b] += diff * (1.0 if cutlass.const_expr(k & 4 >> b) else -1.0)
    for j in cutlass.range_constexpr(3):
        for b in cutlass.range_constexpr(3):
            if cutlass.const_expr(j == b):
                span = g_scalars.load(hi + j) - g_scalars.load(lo + j)
                grad[j, b] = 1.0 + (grad[j, b] - 4.0 * span) * scale
            else:
                grad[j, b] *= scale
            shear[j, b] = mu * g_centers.load(
                23 * cell + 14 + 3 * min(j, b) + max(j, b)
            )
    for j in cutlass.range_constexpr(3):
        for b in cutlass.range_constexpr(3):
            volume[j, b] = cofactor(grad, j, b)
    stiffness = bulk * g_centers.load(23 * cell + 20)
    reference = g_centers.load(23 * cell + 17)
    pressure = (
        bulk
        * (
            g_centers.load(23 * cell + 20) * dot(grad[0, None], volume[0, None])
            - reference
        )
        - mu * reference
    )
    for j in cutlass.range_constexpr(3):
        for b in cutlass.range_constexpr(3):
            stress[j, b] = dot(grad[j, None], shear[None, b]) + pressure * volume[j, b]
            volume[j, b] *= cute.math.sqrt(stiffness)
    if not cute.math.isfinite(norm2(stress)):
        status_flag.store(cutlass.Int32(64), 0)
    else:
        for j in cutlass.range_constexpr(3):
            for b in cutlass.range_constexpr(3):
                shear[j, b] *= scale * scale
                volume[j, b] *= scale
                g_tangent.store(shear[j, b], 18 * i + 3 * j + b)
                g_tangent.store(volume[j, b], 18 * i + 9 + 3 * j + b)
        w, u, sw = local_arrays(3)
        for k in cutlass.range_constexpr(4):
            for b in cutlass.range_constexpr(3):
                w[b] = 1.0 if cutlass.const_expr(k & 4 >> b) else -1.0
            for b in cutlass.range_constexpr(3):
                u[b] = dot(volume[b, None], w)
                sw[b] = dot(shear[b, None], w)
            diagonal = dot(w, sw)
            left = g_cells.load(9 * i + k + 1)
            right = g_cells.load(9 * i + 8 - k)
            for j in cutlass.range_constexpr(3):
                force = scale * dot(stress[j, None], w)
                rhs_add.store(-force, 0 + 3 * left + j)
                rhs_add.store(force, 0 + 3 * right + j)
                for b in cutlass.range_constexpr(3):
                    value = u[j] * u[b] + (
                        diagonal if cutlass.const_expr(j == b) else 0.0
                    )
                    inv_add.store(value, 0 + g_width * (3 * left + j) + 3 + b)
                    inv_add.store(value, 0 + g_width * (3 * right + j) + 3 + b)


@aot_kernel("solver_mpm_assembly_assemble")
@variants(
    GridAssemblySpec(0, False),
    GridAssemblySpec(1, False),
    GridAssemblySpec(2, False),
    GridAssemblySpec(3, False),
    GridAssemblySpec(4, False),
    GridAssemblySpec(5, False),
    GridAssemblySpec(6, False),
    GridAssemblySpec(7, False),
    GridAssemblySpec(8, False),
    GridAssemblySpec(9, False),
    GridAssemblySpec(0, True),
)
class GridAssemblyKernel(CuteKernel[GridAssemblySpec]):
    @classmethod
    def default_spec(cls) -> GridAssemblySpec:
        return GridAssemblySpec(0, False)

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="assemble",
            tensors=(
                SymbolicTensorSpec(
                    "ids",
                    "int32",
                    (SymDim("ids0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "mapping",
                    "int32",
                    (SymDim("mapping0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "layout",
                    "int32",
                    (SymDim("layout0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "ints",
                    "int32",
                    (SymDim("ints0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "status",
                    "int32",
                    (SymDim("status0"),),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "diagnostic",
                    "int32",
                    (SymDim("diagnostic0"),),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "rows",
                    "int32",
                    (SymDim("rows0"),),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "meta",
                    "int32",
                    (SymDim("meta0"),),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "coeff",
                    "float32",
                    (SymDim("coeff0"),),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "scalars",
                    "float32",
                    (SymDim("scalars0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "param",
                    "float32",
                    (SymDim("param0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "centers",
                    "float32",
                    (SymDim("centers0"),),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "pos",
                    "float32",
                    (SymDim("pos0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "grid_v",
                    "float32",
                    (SymDim("grid_v0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "inv",
                    "float32",
                    (SymDim("inv0"),),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "rhs",
                    "float32",
                    (SymDim("rhs0"),),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "bulk",
                    "float32",
                    (SymDim("bulk0"),),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "cells",
                    "int32",
                    (SymDim("cells0"),),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "tangent",
                    "float32",
                    (SymDim("tangent0"),),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "control",
                    "int32",
                    (SymDim("control0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "slots",
                    "int32",
                    (SymDim("slots0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "mapped",
                    "int32",
                    (SymDim("mapped0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "inputs",
                    "float32",
                    (SymDim("inputs0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "bits",
                    "uint32",
                    (SymDim("bits0"),),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "active",
                    "int32",
                    (SymDim("active0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "fem_rows",
                    "int32",
                    (
                        SymDim("fem_rows0"),
                        SymDim("fem_rows1"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "fem_cols",
                    "int32",
                    (SymDim("fem_cols0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "degrees",
                    "int32",
                    (SymDim("degrees0"),),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "scan",
                    "int32",
                    (SymDim("scan0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
            ),
            enable_tvm_ffi=False,
        )

    def launch_config(self, workers: int) -> LaunchConfig:
        assert workers > 0
        return LaunchConfig(grid=(workers, 1, 1), block=(128, 1, 1))

    @cute.jit
    def launch(
        self,
        workers: Int32,
        n: Int32,
        cap: Int32,
        total: Int32,
        width: Int32,
        grid_only: Int32,
        sparse: Int32,
        h: Float32,
        dt: Float32,
        ids: CuteTensorLike,
        mapping: CuteTensorLike,
        layout: CuteTensorLike,
        ints: CuteTensorLike,
        status: Addressable,
        diagnostic: Addressable,
        rows: CuteTensorLike,
        meta: CuteTensorLike,
        coeff: CuteTensorLike,
        scalars: CuteTensorLike,
        param: CuteTensorLike,
        centers: CuteTensorLike,
        pos: CuteTensorLike,
        grid_v: CuteTensorLike,
        inv: Addressable,
        rhs: Addressable,
        bulk: CuteTensorLike,
        cells: CuteTensorLike,
        tangent: CuteTensorLike,
        control: CuteTensorLike,
        slots: CuteTensorLike,
        mapped: CuteTensorLike,
        inputs: CuteTensorLike,
        contact_cap: Int32,
        stride: Int32,
        embedded: Int32,
        planes: Int32,
        plane_pitch: Int32,
        words: Int32,
        bits: Addressable,
        active: CuteTensorLike,
        fem_rows: CuteTensorLike,
        fem_cols: CuteTensorLike,
        degrees: CuteTensorLike,
        packed: Int32,
        entries: Int32,
        scan: CuteTensorLike,
        stream: CuteStreamLike,
    ) -> None:
        ids_view: GMemRead[I32] = GMemRead(ids, alignment_bytes=4)
        mapping_view: GMemRead[I32] = GMemRead(mapping, alignment_bytes=4)
        layout_view: GMemRead[I32] = GMemRead(layout, alignment_bytes=4)
        ints_view: GMemRead[I32] = GMemRead(ints, alignment_bytes=4)
        status_view: GMemReadWrite[I32] = GMemReadWrite(status, alignment_bytes=4)
        diagnostic_view: GMemReadWrite[I32] = GMemReadWrite(
            diagnostic, alignment_bytes=4
        )
        rows_view: GMemReadWrite[I32] = GMemReadWrite(rows, alignment_bytes=4)
        meta_view: GMemReadWrite[I32] = GMemReadWrite(meta, alignment_bytes=4)
        coeff_view: GMemReadWrite[F32] = GMemReadWrite(coeff, alignment_bytes=4)
        scalars_view: GMemRead[F32] = GMemRead(scalars, alignment_bytes=4)
        param_view: GMemRead[F32] = GMemRead(param, alignment_bytes=4)
        centers_view: GMemReadWrite[F32] = GMemReadWrite(centers, alignment_bytes=4)
        pos_view: GMemRead[F32] = GMemRead(pos, alignment_bytes=4)
        grid_v_view: GMemRead[F32] = GMemRead(grid_v, alignment_bytes=4)
        inv_view: GMemReadWrite[F32] = GMemReadWrite(inv, alignment_bytes=4)
        rhs_view: GMemReadWrite[F32] = GMemReadWrite(rhs, alignment_bytes=4)
        bulk_view: GMemReadWrite[F32] = GMemReadWrite(bulk, alignment_bytes=4)
        cells_view: GMemReadWrite[I32] = GMemReadWrite(cells, alignment_bytes=4)
        tangent_view: GMemReadWrite[F32] = GMemReadWrite(tangent, alignment_bytes=4)
        control_view: GMemRead[I32] = GMemRead(control, alignment_bytes=4)
        slots_view: GMemRead[I32] = GMemRead(slots, alignment_bytes=4)
        mapped_view: GMemRead[I32] = GMemRead(mapped, alignment_bytes=4)
        inputs_view: GMemRead[F32] = GMemRead(inputs, alignment_bytes=4)
        bits_view: GMemReadWrite[U32] = GMemReadWrite(bits, alignment_bytes=4)
        active_view: GMemRead[I32] = GMemRead(active, alignment_bytes=4)
        fem_rows_view: GMemRead[I32] = GMemRead(fem_rows, alignment_bytes=4)
        fem_cols_view: GMemRead[I32] = GMemRead(fem_cols, alignment_bytes=4)
        degrees_view: GMemReadWrite[I32] = GMemReadWrite(degrees, alignment_bytes=4)
        scan_view: GMemRead[I32] = GMemRead(scan, alignment_bytes=4)
        status_component = AtomicFlags(self.spec, status.iterator)
        diagnostic_component = AtomicFlags(self.spec, diagnostic.iterator)
        rhs_component = VectorAdd(self.spec, rhs.iterator)
        inv_component = VectorAdd(self.spec, inv.iterator)
        bits_component = BitsOr(self.spec, bits.iterator)
        self.kernel(
            workers,
            n,
            cap,
            total,
            width,
            grid_only,
            sparse,
            h,
            dt,
            ids_view,
            mapping_view,
            layout_view,
            ints_view,
            status_view,
            diagnostic_view,
            rows_view,
            meta_view,
            coeff_view,
            scalars_view,
            param_view,
            centers_view,
            pos_view,
            grid_v_view,
            inv_view,
            rhs_view,
            bulk_view,
            cells_view,
            tangent_view,
            control_view,
            slots_view,
            mapped_view,
            inputs_view,
            contact_cap,
            stride,
            embedded,
            planes,
            plane_pitch,
            words,
            bits_view,
            active_view,
            fem_rows_view,
            fem_cols_view,
            degrees_view,
            packed,
            entries,
            scan_view,
            cute.size(mapping, mode=[0]),
            status_component,
            diagnostic_component,
            rhs_component,
            inv_component,
            bits_component,
        ).launch(grid=(workers, 1, 1), block=(128, 1, 1), stream=stream)

    @cute.kernel
    def kernel(
        self,
        g_workers: Int32,
        g_n: Int32,
        g_cap: Int32,
        g_total: Int32,
        g_width: Int32,
        g_grid_only: Int32,
        g_sparse: Int32,
        g_h: Float32,
        g_dt: Float32,
        g_ids: GMemRead[I32],
        g_mapping: GMemRead[I32],
        g_layout: GMemRead[I32],
        g_ints: GMemRead[I32],
        g_status: GMemReadWrite[I32],
        g_diagnostic: GMemReadWrite[I32],
        g_rows: GMemReadWrite[I32],
        g_meta: GMemReadWrite[I32],
        g_coeff: GMemReadWrite[F32],
        g_scalars: GMemRead[F32],
        g_param: GMemRead[F32],
        g_centers: GMemReadWrite[F32],
        g_pos: GMemRead[F32],
        g_grid_v: GMemRead[F32],
        g_inv: GMemReadWrite[F32],
        g_rhs: GMemReadWrite[F32],
        g_bulk: GMemReadWrite[F32],
        g_cells: GMemReadWrite[I32],
        g_tangent: GMemReadWrite[F32],
        g_control: GMemRead[I32],
        g_slots: GMemRead[I32],
        g_mapped: GMemRead[I32],
        g_inputs: GMemRead[F32],
        g_contact_cap: Int32,
        g_stride: Int32,
        g_embedded: Int32,
        g_planes: Int32,
        g_plane_pitch: Int32,
        g_words: Int32,
        g_bits: GMemReadWrite[U32],
        g_active: GMemRead[I32],
        g_fem_rows: GMemRead[I32],
        g_fem_cols: GMemRead[I32],
        g_degrees: GMemReadWrite[I32],
        g_packed: Int32,
        g_entries: Int32,
        g_scan: GMemRead[I32],
        mapping_count: Int32,
        status_component: AtomicFlags[GridAssemblySpec],
        diagnostic_component: AtomicFlags[GridAssemblySpec],
        rhs_component: VectorAdd,
        inv_component: VectorAdd,
        bits_component: BitsOr,
    ) -> None:
        status_flag: GMemWrite[I32] = GMemWrite(status_component, alignment_bytes=4)
        diagnostic_flag: GMemWrite[I32] = GMemWrite(
            diagnostic_component, alignment_bytes=4
        )
        rhs_add: GMemWrite[F32] = GMemWrite(rhs_component, alignment_bytes=4)
        inv_add: GMemWrite[F32] = GMemWrite(inv_component, alignment_bytes=4)
        bits_or: GMemWrite[U32] = GMemWrite(bits_component, alignment_bytes=4)
        stage = cutlass.const_expr(self.spec.stage)
        layered = cutlass.const_expr(self.spec.layered)
        tid = cute.arch.block_idx()[0] * 128 + cute.arch.thread_idx()[0]
        step = g_workers * 128
        lane = tid % 32
        if cutlass.const_expr(stage == 0):
            for i in cutlass.range(tid, g_layout.load(0), step):
                _topology(
                    g_workers,
                    g_n,
                    g_cap,
                    g_total,
                    g_width,
                    g_grid_only,
                    g_sparse,
                    g_h,
                    g_dt,
                    g_ids,
                    g_mapping,
                    g_layout,
                    g_ints,
                    g_status,
                    g_diagnostic,
                    g_rows,
                    g_meta,
                    g_coeff,
                    g_scalars,
                    g_param,
                    g_centers,
                    g_pos,
                    g_grid_v,
                    g_inv,
                    g_rhs,
                    g_bulk,
                    g_cells,
                    g_tangent,
                    g_control,
                    g_slots,
                    g_mapped,
                    g_inputs,
                    g_contact_cap,
                    g_stride,
                    g_embedded,
                    g_planes,
                    g_plane_pitch,
                    g_words,
                    g_bits,
                    g_active,
                    g_fem_rows,
                    g_fem_cols,
                    g_degrees,
                    g_packed,
                    g_entries,
                    g_scan,
                    mapping_count,
                    status_flag,
                    diagnostic_flag,
                    rhs_add,
                    inv_add,
                    bits_or,
                    layered,
                    i,
                )
        elif cutlass.const_expr(stage == 1):
            for i in cutlass.range(tid, g_layout.load(0), step):
                m = g_scalars.load(g_ints.load(Field.particle_mass) + i) / (g_dt * g_dt)
                for j in cutlass.range_constexpr(3):
                    g_rhs.store(
                        m
                        * (
                            g_scalars.load(g_ints.load(Field.inertia) + 3 * i + j)
                            - g_pos.load(3 * i + j)
                        ),
                        3 * i + j,
                    )
                    for k in cutlass.range_constexpr(3):
                        g_inv.store(
                            m if cutlass.const_expr(j == k) else 0.0,
                            g_width * (3 * i + j) + 3 + k,
                        )
        elif cutlass.const_expr(stage == 2):
            for i in cutlass.range(tid, g_layout.load(0), step):
                cell = g_cells.load(9 * i)
                if cell >= 0:
                    _stable_tangent(
                        g_workers,
                        g_n,
                        g_cap,
                        g_total,
                        g_width,
                        g_grid_only,
                        g_sparse,
                        g_h,
                        g_dt,
                        g_ids,
                        g_mapping,
                        g_layout,
                        g_ints,
                        g_status,
                        g_diagnostic,
                        g_rows,
                        g_meta,
                        g_coeff,
                        g_scalars,
                        g_param,
                        g_centers,
                        g_pos,
                        g_grid_v,
                        g_inv,
                        g_rhs,
                        g_bulk,
                        g_cells,
                        g_tangent,
                        g_control,
                        g_slots,
                        g_mapped,
                        g_inputs,
                        g_contact_cap,
                        g_stride,
                        g_embedded,
                        g_planes,
                        g_plane_pitch,
                        g_words,
                        g_bits,
                        g_active,
                        g_fem_rows,
                        g_fem_cols,
                        g_degrees,
                        g_packed,
                        g_entries,
                        g_scan,
                        mapping_count,
                        status_flag,
                        diagnostic_flag,
                        rhs_add,
                        inv_add,
                        bits_or,
                        i,
                        cell,
                    )
        elif cutlass.const_expr(stage == 3):
            for i in cutlass.range(tid, g_layout.load(0), step):
                free = g_ints.load(g_ints.load(Field.particle_flags) + i) & 1 != 0
                for j in cutlass.range_constexpr(3):
                    value = g_inv.load(g_width * (3 * i + j) + j + 3)
                    if free and (not value > 0.0 or not cute.math.isfinite(value)):
                        diagnostic_flag.store(cutlass.Int32(1), 0)
                    g_bulk.store(value if free else 0.0, 3 * i + j)
                    if not free:
                        g_rhs.store(0.0, 3 * i + j)
        elif cutlass.const_expr(stage == 4):
            if g_status.load(0) == 0 and g_diagnostic.load(0) == 0:
                for row in cutlass.range(tid // 32, g_layout.load(0), step // 32):
                    for k in cutlass.range(
                        9 * g_rows.load(4 * row) + lane,
                        9 * g_rows.load(4 * row + 1),
                        32,
                    ):
                        g_coeff.store(0.0, k)
        elif cutlass.const_expr(stage == 5):
            for i in cutlass.range(tid, g_layout.load(0), step):
                cell = g_cells.load(9 * i)
                if cell >= 0:
                    for j in cutlass.range_constexpr(3):
                        mean = cutlass.Float32(0)
                        (grad,) = local_arrays(1)
                        grad.fill(0.0)
                        for k in cutlass.range_constexpr(8):
                            node = g_cells.load(9 * i + k + 1)
                            value = g_grid_v.load(3 * node + j)
                            mean += value * 0.125
                            for b in cutlass.range_constexpr(3):
                                sign = 1.0 if cutlass.const_expr(k & 4 >> b) else -1.0
                                grad[b] += value * sign * (0.25 / g_h)
                        g_centers.store(mean, 23 * cell + 2 + j)
                        for b in cutlass.range_constexpr(3):
                            g_centers.store(grad[b], 23 * cell + 5 + 3 * j + b)
        elif cutlass.const_expr(stage == 6):
            if tid == 0:
                g_degrees.store(0, 0)
            for k in cutlass.range(g_layout.load(2) + 1 + tid, g_total + 1, step):
                g_degrees.store(0, k)
            for row in cutlass.range(tid // 32, g_layout.load(2), step // 32):
                base, count = _support(
                    g_workers,
                    g_n,
                    g_cap,
                    g_total,
                    g_width,
                    g_grid_only,
                    g_sparse,
                    g_h,
                    g_dt,
                    g_ids,
                    g_mapping,
                    g_layout,
                    g_ints,
                    g_status,
                    g_diagnostic,
                    g_rows,
                    g_meta,
                    g_coeff,
                    g_scalars,
                    g_param,
                    g_centers,
                    g_pos,
                    g_grid_v,
                    g_inv,
                    g_rhs,
                    g_bulk,
                    g_cells,
                    g_tangent,
                    g_control,
                    g_slots,
                    g_mapped,
                    g_inputs,
                    g_contact_cap,
                    g_stride,
                    g_embedded,
                    g_planes,
                    g_plane_pitch,
                    g_words,
                    g_bits,
                    g_active,
                    g_fem_rows,
                    g_fem_cols,
                    g_degrees,
                    g_packed,
                    g_entries,
                    g_scan,
                    mapping_count,
                    status_flag,
                    diagnostic_flag,
                    rhs_add,
                    inv_add,
                    bits_or,
                    row,
                )
                for j in cutlass.range(lane, count, 32):
                    g_bits.store(cutlass.Uint32(0), base + j)
        elif cutlass.const_expr(stage == 7):
            _mark_support(
                g_workers,
                g_n,
                g_cap,
                g_total,
                g_width,
                g_grid_only,
                g_sparse,
                g_h,
                g_dt,
                g_ids,
                g_mapping,
                g_layout,
                g_ints,
                g_status,
                g_diagnostic,
                g_rows,
                g_meta,
                g_coeff,
                g_scalars,
                g_param,
                g_centers,
                g_pos,
                g_grid_v,
                g_inv,
                g_rhs,
                g_bulk,
                g_cells,
                g_tangent,
                g_control,
                g_slots,
                g_mapped,
                g_inputs,
                g_contact_cap,
                g_stride,
                g_embedded,
                g_planes,
                g_plane_pitch,
                g_words,
                g_bits,
                g_active,
                g_fem_rows,
                g_fem_cols,
                g_degrees,
                g_packed,
                g_entries,
                g_scan,
                mapping_count,
                status_flag,
                diagnostic_flag,
                rhs_add,
                inv_add,
                bits_or,
                tid,
                step,
            )
        elif cutlass.const_expr(stage == 8):
            for row in cutlass.range(tid // 32, g_layout.load(2), step // 32):
                base, count = _support(
                    g_workers,
                    g_n,
                    g_cap,
                    g_total,
                    g_width,
                    g_grid_only,
                    g_sparse,
                    g_h,
                    g_dt,
                    g_ids,
                    g_mapping,
                    g_layout,
                    g_ints,
                    g_status,
                    g_diagnostic,
                    g_rows,
                    g_meta,
                    g_coeff,
                    g_scalars,
                    g_param,
                    g_centers,
                    g_pos,
                    g_grid_v,
                    g_inv,
                    g_rhs,
                    g_bulk,
                    g_cells,
                    g_tangent,
                    g_control,
                    g_slots,
                    g_mapped,
                    g_inputs,
                    g_contact_cap,
                    g_stride,
                    g_embedded,
                    g_planes,
                    g_plane_pitch,
                    g_words,
                    g_bits,
                    g_active,
                    g_fem_rows,
                    g_fem_cols,
                    g_degrees,
                    g_packed,
                    g_entries,
                    g_scan,
                    mapping_count,
                    status_flag,
                    diagnostic_flag,
                    rhs_add,
                    inv_add,
                    bits_or,
                    row,
                )
                diag = row
                if g_packed != 0 and row < g_layout.load(0):
                    diag = cutlass.Int32(13) + 32 * cutlass.Int32(g_ids.load(row) < 0)
                degree = cutlass.Int32(0)
                for j in cutlass.range(lane, count, 32):
                    mask = g_bits.load(base + j)
                    if diag >> 5 == j:
                        mask |= cutlass.Uint32(1) << (diag & 31)
                        g_bits.store(mask, base + j)
                    degree += cutlass.Int32(cute.arch.popc(mask))
                for level in cutlass.range_constexpr(5):
                    degree += cute.arch.shuffle_sync_down(degree, 16 >> level)
                if lane == 0:
                    g_degrees.store(degree, row + 1)
        else:
            _compact(
                g_workers,
                g_n,
                g_cap,
                g_total,
                g_width,
                g_grid_only,
                g_sparse,
                g_h,
                g_dt,
                g_ids,
                g_mapping,
                g_layout,
                g_ints,
                g_status,
                g_diagnostic,
                g_rows,
                g_meta,
                g_coeff,
                g_scalars,
                g_param,
                g_centers,
                g_pos,
                g_grid_v,
                g_inv,
                g_rhs,
                g_bulk,
                g_cells,
                g_tangent,
                g_control,
                g_slots,
                g_mapped,
                g_inputs,
                g_contact_cap,
                g_stride,
                g_embedded,
                g_planes,
                g_plane_pitch,
                g_words,
                g_bits,
                g_active,
                g_fem_rows,
                g_fem_cols,
                g_degrees,
                g_packed,
                g_entries,
                g_scan,
                mapping_count,
                status_flag,
                diagnostic_flag,
                rhs_add,
                inv_add,
                bits_or,
                tid,
                step,
            )
