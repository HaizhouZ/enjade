"""Sparse APIC transfer between particles and grid."""

from __future__ import annotations

from cutlass.base_dsl.typing import Constexpr
from cutlass.cute import Boolean, Float, Float32, Int32, Integer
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
from enjade.backend.math.common import determinant, dot
from enjade.backend.math.spec import LocalTensor
from enjade.backend.views.common import local_arrays
from enjade.core.fields.spec import Field
from enjade.core.operators.mpm_stencil.common import (
    cell_node,
    grid_coords,
    lattice,
    lattice_pos,
    offset3,
    shape,
    stencil_node,
)
from enjade.domains.mpm.mpm_apic.components import AddFloat, AddInt, OrBits
from enjade.domains.mpm.mpm_apic.spec import VARIANTS, TransferSpec


@common_kernel
@cute.jit
def load_vector(x: GMemReadWrite[F32], offset: int | Integer) -> LocalTensor:
    (v,) = local_arrays(1)
    for j in cutlass.range_constexpr(3):
        v[j] = x.load(offset + j)
    return v


@common_kernel
@cute.jit
def load_matrix(x: GMemReadWrite[F32], offset: int | Integer) -> LocalTensor:
    (v,) = local_arrays(1, (3, 3))
    for j in cutlass.range_constexpr(3):
        for k in cutlass.range_constexpr(3):
            v[j, k] = x.load(offset + 3 * j + k)
    return v


@common_kernel
@cute.jit
def _layer(
    g_offsets: GMemRead[I32],
    layered: Constexpr[bool],
    p: int | Integer,
) -> Int32:
    offset = cutlass.Int32(0)
    if cutlass.const_expr(layered):
        offset = g_offsets.load(p)
    return offset


@common_kernel
@cute.jit
def _cell_slot(
    g_offsets: GMemRead[I32],
    g_n: Int32,
    g_mapping: GMemReadWrite[I32],
    layered: Constexpr[bool],
    p: int | Integer,
    c: int | Integer,
) -> int | Integer:
    slot = c
    if cutlass.const_expr(layered):
        slot = g_mapping.load(g_offsets.load(p) + cell_node(c, g_n))
    return slot


@common_kernel
@cute.jit
def _deposit(
    g_workers: Int32,
    g_offsets: GMemRead[I32],
    g_n: Int32,
    g_count: Int32,
    g_cap: Int32,
    g_boundary: Int32,
    g_has_bulk: Int32,
    g_fem: Int32,
    g_rigid_nodes: Int32,
    g_h: Float32,
    g_dt: Float32,
    g_hardening: Float32,
    g_gx: Float32,
    g_gy: Float32,
    g_gz: Float32,
    g_x: GMemReadWrite[F32],
    g_v: GMemReadWrite[F32],
    g_F: GMemReadWrite[F32],
    g_G: GMemReadWrite[F32],
    g_mass: GMemRead[F32],
    g_vol: GMemRead[F32],
    g_jp: GMemRead[F32],
    g_centers: GMemReadWrite[F32],
    g_grid_v: GMemReadWrite[F32],
    g_force: GMemRead[F32],
    g_pos: GMemReadWrite[F32],
    g_world_target: GMemReadWrite[F32],
    g_velocity: GMemReadWrite[F32],
    g_initial: GMemReadWrite[F32],
    g_ids: GMemReadWrite[I32],
    g_mapping: GMemReadWrite[I32],
    g_layout: GMemReadWrite[I32],
    g_ints: GMemReadWrite[I32],
    g_status: GMemReadWrite[I32],
    g_solver_status: GMemReadWrite[I32],
    g_embedding: GMemRead[I32],
    g_mapped: GMemReadWrite[I32],
    g_scalars: GMemReadWrite[F32],
    g_weights: GMemRead[F32],
    g_mask: GMemReadWrite[U32],
    g_prefix: GMemReadWrite[I32],
    g_scan: GMemRead[I32],
    g_bins: GMemReadWrite[I32],
    g_starts: GMemRead[I32],
    g_order: GMemReadWrite[I32],
    g_slot: GMemReadWrite[I32],
    g_coefficients: GMemRead[F32],
    g_loaded_fields: GMemRead[I32],
    jp_count: Int32,
    coefficients_count: Int32,
    mask_count: Int32,
    status_flag: GMemWrite[I32],
    solver_flag: GMemWrite[I32],
    mask_or: GMemWrite[U32],
    bins_add: GMemReadWrite[I32],
    centers_add: GMemReadWrite[F32],
    p: int | Integer,
    f: CuteTensorLike,
    jac: float | Float,
    stiffness: LocalTensor,
    w: float | Float,
    d: CuteTensorLike,
    out: LocalTensor,
    out_base: int | Integer,
    scatter: Constexpr[bool],
    pressure: Constexpr[bool],
) -> None:
    wm, wv = (w * g_mass.load(p), w * g_vol.load(p))
    g = load_matrix(g_G, 9 * p)
    (moment,) = local_arrays(1, (23,))
    moment[1] = wv
    for j in cutlass.range_constexpr(3):
        vel = g_v.load(3 * p + j)
        moment[2 + j] = wm * (vel + dot(g[j, None], d))
        for k in cutlass.range_constexpr(3):
            moment[5 + 3 * j + k] = wm * g[j, k]
            if cutlass.const_expr(k >= j):
                moment[14 + 3 * j + k] = wv * stiffness[0] * dot(f[j, None], f[k, None])
    moment[17] = wv * stiffness[1] * jac
    moment[20] = wv * stiffness[2] * jac * jac
    if cutlass.const_expr(pressure):
        moment[21] = wv * jac if stiffness[0] > 0.0 else cutlass.Float32(0.0)
        if jp_count > 0:
            moment[21] *= g_jp.load(p)
    for j in cutlass.range_constexpr(1, 23):
        if cutlass.const_expr(j != 21 or pressure):
            if cutlass.const_expr(scatter):
                centers_add.store(moment[j], out_base + j)
            else:
                out[j] += moment[j]


@common_kernel
@cute.jit
def _material(
    g_workers: Int32,
    g_offsets: GMemRead[I32],
    g_n: Int32,
    g_count: Int32,
    g_cap: Int32,
    g_boundary: Int32,
    g_has_bulk: Int32,
    g_fem: Int32,
    g_rigid_nodes: Int32,
    g_h: Float32,
    g_dt: Float32,
    g_hardening: Float32,
    g_gx: Float32,
    g_gy: Float32,
    g_gz: Float32,
    g_x: GMemReadWrite[F32],
    g_v: GMemReadWrite[F32],
    g_F: GMemReadWrite[F32],
    g_G: GMemReadWrite[F32],
    g_mass: GMemRead[F32],
    g_vol: GMemRead[F32],
    g_jp: GMemRead[F32],
    g_centers: GMemReadWrite[F32],
    g_grid_v: GMemReadWrite[F32],
    g_force: GMemRead[F32],
    g_pos: GMemReadWrite[F32],
    g_world_target: GMemReadWrite[F32],
    g_velocity: GMemReadWrite[F32],
    g_initial: GMemReadWrite[F32],
    g_ids: GMemReadWrite[I32],
    g_mapping: GMemReadWrite[I32],
    g_layout: GMemReadWrite[I32],
    g_ints: GMemReadWrite[I32],
    g_status: GMemReadWrite[I32],
    g_solver_status: GMemReadWrite[I32],
    g_embedding: GMemRead[I32],
    g_mapped: GMemReadWrite[I32],
    g_scalars: GMemReadWrite[F32],
    g_weights: GMemRead[F32],
    g_mask: GMemReadWrite[U32],
    g_prefix: GMemReadWrite[I32],
    g_scan: GMemRead[I32],
    g_bins: GMemReadWrite[I32],
    g_starts: GMemRead[I32],
    g_order: GMemReadWrite[I32],
    g_slot: GMemReadWrite[I32],
    g_coefficients: GMemRead[F32],
    g_loaded_fields: GMemRead[I32],
    jp_count: Int32,
    coefficients_count: Int32,
    mask_count: Int32,
    status_flag: GMemWrite[I32],
    solver_flag: GMemWrite[I32],
    mask_or: GMemWrite[U32],
    bins_add: GMemReadWrite[I32],
    centers_add: GMemReadWrite[F32],
    p: int | Integer,
    f: CuteTensorLike,
    stiffness: LocalTensor,
) -> tuple[float | Float, Boolean]:
    jac = cutlass.Float32(determinant(f))
    hardening = g_hardening
    stiffness.fill(1.0)
    if coefficients_count > 0:
        hardening = g_coefficients.load(4 * p + 3)
        for j in cutlass.range_constexpr(3):
            stiffness[j] = g_coefficients.load(4 * p + j)
    factor = cutlass.Float32(1.0)
    if hardening != 0.0:
        factor = cute.math.exp(hardening * (1.0 - g_jp.load(p)))
    for j in cutlass.range_constexpr(3):
        stiffness[j] *= factor
    valid = (
        cute.math.isfinite(jac)
        and abs(jac) < 10000000000.0
        and cute.math.isfinite(factor)
    )
    if not valid:
        status_flag.store(cutlass.Int32(4), 0)
    return (jac, valid)


@common_kernel
@cute.jit
def _scatter(
    g_workers: Int32,
    g_offsets: GMemRead[I32],
    g_n: Int32,
    g_count: Int32,
    g_cap: Int32,
    g_boundary: Int32,
    g_has_bulk: Int32,
    g_fem: Int32,
    g_rigid_nodes: Int32,
    g_h: Float32,
    g_dt: Float32,
    g_hardening: Float32,
    g_gx: Float32,
    g_gy: Float32,
    g_gz: Float32,
    g_x: GMemReadWrite[F32],
    g_v: GMemReadWrite[F32],
    g_F: GMemReadWrite[F32],
    g_G: GMemReadWrite[F32],
    g_mass: GMemRead[F32],
    g_vol: GMemRead[F32],
    g_jp: GMemRead[F32],
    g_centers: GMemReadWrite[F32],
    g_grid_v: GMemReadWrite[F32],
    g_force: GMemRead[F32],
    g_pos: GMemReadWrite[F32],
    g_world_target: GMemReadWrite[F32],
    g_velocity: GMemReadWrite[F32],
    g_initial: GMemReadWrite[F32],
    g_ids: GMemReadWrite[I32],
    g_mapping: GMemReadWrite[I32],
    g_layout: GMemReadWrite[I32],
    g_ints: GMemReadWrite[I32],
    g_status: GMemReadWrite[I32],
    g_solver_status: GMemReadWrite[I32],
    g_embedding: GMemRead[I32],
    g_mapped: GMemReadWrite[I32],
    g_scalars: GMemReadWrite[F32],
    g_weights: GMemRead[F32],
    g_mask: GMemReadWrite[U32],
    g_prefix: GMemReadWrite[I32],
    g_scan: GMemRead[I32],
    g_bins: GMemReadWrite[I32],
    g_starts: GMemRead[I32],
    g_order: GMemReadWrite[I32],
    g_slot: GMemReadWrite[I32],
    g_coefficients: GMemRead[F32],
    g_loaded_fields: GMemRead[I32],
    jp_count: Int32,
    coefficients_count: Int32,
    mask_count: Int32,
    status_flag: GMemWrite[I32],
    solver_flag: GMemWrite[I32],
    mask_or: GMemWrite[U32],
    bins_add: GMemReadWrite[I32],
    centers_add: GMemReadWrite[F32],
    layered: Constexpr[bool],
    p: int | Integer,
    sorted_bins: Constexpr[bool],
    pressure: Constexpr[bool],
) -> None:
    n, m = (g_n, g_n - 1)
    x = load_vector(g_x, 3 * p)
    r, d, stiffness = local_arrays(3)
    base, valid = lattice(x, m, g_h, 0.5, r)
    if not valid:
        status_flag.store(cutlass.Int32(1), 0)
        if cutlass.const_expr(sorted_bins):
            g_slot.store(-1, p)
    else:
        f = load_matrix(g_F, 9 * p)
        jac = cutlass.Float32(0)
        if cutlass.const_expr(sorted_bins):
            b = base
            g_slot.store(bins_add.load((0 + b + 1, cutlass.Int32(1))), p)
        else:
            jac, valid = _material(
                g_workers,
                g_offsets,
                g_n,
                g_count,
                g_cap,
                g_boundary,
                g_has_bulk,
                g_fem,
                g_rigid_nodes,
                g_h,
                g_dt,
                g_hardening,
                g_gx,
                g_gy,
                g_gz,
                g_x,
                g_v,
                g_F,
                g_G,
                g_mass,
                g_vol,
                g_jp,
                g_centers,
                g_grid_v,
                g_force,
                g_pos,
                g_world_target,
                g_velocity,
                g_initial,
                g_ids,
                g_mapping,
                g_layout,
                g_ints,
                g_status,
                g_solver_status,
                g_embedding,
                g_mapped,
                g_scalars,
                g_weights,
                g_mask,
                g_prefix,
                g_scan,
                g_bins,
                g_starts,
                g_order,
                g_slot,
                g_coefficients,
                g_loaded_fields,
                jp_count,
                coefficients_count,
                mask_count,
                status_flag,
                solver_flag,
                mask_or,
                bins_add,
                centers_add,
                p,
                f,
                stiffness,
            )
        if cutlass.const_expr(layered):
            valid = valid and g_status.load(0) == 0
        if valid:
            for corner in cutlass.range_constexpr(8):
                w = shape(r, corner)
                if w != 0.0:
                    c = base + offset3(corner, m)
                    slot = _cell_slot(
                        g_offsets,
                        g_n,
                        g_mapping,
                        layered,
                        p,
                        c,
                    )
                    (out,) = local_arrays(1, (23,))
                    out_base = 23 * max(slot, 0)
                    previous = centers_add.load((out_base, w * g_mass.load(p)))
                    if cutlass.const_expr(not layered):
                        previous_active = previous == 0.0
                        if previous_active:
                            node = cell_node(c, n)
                            for j in cutlass.range_constexpr(8):
                                idx = node + offset3(j, n)
                                mask_or.store(
                                    cutlass.Uint32(1) << idx % 32, 0 + idx // 32
                                )
                    if cutlass.const_expr(not sorted_bins):
                        lattice_pos(c, m, g_h, d)
                        for j in cutlass.range_constexpr(3):
                            d[j] = d[j] + 0.5 * g_h - x[j]
                        _deposit(
                            g_workers,
                            g_offsets,
                            g_n,
                            g_count,
                            g_cap,
                            g_boundary,
                            g_has_bulk,
                            g_fem,
                            g_rigid_nodes,
                            g_h,
                            g_dt,
                            g_hardening,
                            g_gx,
                            g_gy,
                            g_gz,
                            g_x,
                            g_v,
                            g_F,
                            g_G,
                            g_mass,
                            g_vol,
                            g_jp,
                            g_centers,
                            g_grid_v,
                            g_force,
                            g_pos,
                            g_world_target,
                            g_velocity,
                            g_initial,
                            g_ids,
                            g_mapping,
                            g_layout,
                            g_ints,
                            g_status,
                            g_solver_status,
                            g_embedding,
                            g_mapped,
                            g_scalars,
                            g_weights,
                            g_mask,
                            g_prefix,
                            g_scan,
                            g_bins,
                            g_starts,
                            g_order,
                            g_slot,
                            g_coefficients,
                            g_loaded_fields,
                            jp_count,
                            coefficients_count,
                            mask_count,
                            status_flag,
                            solver_flag,
                            mask_or,
                            bins_add,
                            centers_add,
                            p,
                            f,
                            jac,
                            stiffness,
                            w,
                            d,
                            out,
                            out_base,
                            True,
                            pressure,
                        )


@common_kernel
@cute.jit
def _gather_centers(
    g_workers: Int32,
    g_offsets: GMemRead[I32],
    g_n: Int32,
    g_count: Int32,
    g_cap: Int32,
    g_boundary: Int32,
    g_has_bulk: Int32,
    g_fem: Int32,
    g_rigid_nodes: Int32,
    g_h: Float32,
    g_dt: Float32,
    g_hardening: Float32,
    g_gx: Float32,
    g_gy: Float32,
    g_gz: Float32,
    g_x: GMemReadWrite[F32],
    g_v: GMemReadWrite[F32],
    g_F: GMemReadWrite[F32],
    g_G: GMemReadWrite[F32],
    g_mass: GMemRead[F32],
    g_vol: GMemRead[F32],
    g_jp: GMemRead[F32],
    g_centers: GMemReadWrite[F32],
    g_grid_v: GMemReadWrite[F32],
    g_force: GMemRead[F32],
    g_pos: GMemReadWrite[F32],
    g_world_target: GMemReadWrite[F32],
    g_velocity: GMemReadWrite[F32],
    g_initial: GMemReadWrite[F32],
    g_ids: GMemReadWrite[I32],
    g_mapping: GMemReadWrite[I32],
    g_layout: GMemReadWrite[I32],
    g_ints: GMemReadWrite[I32],
    g_status: GMemReadWrite[I32],
    g_solver_status: GMemReadWrite[I32],
    g_embedding: GMemRead[I32],
    g_mapped: GMemReadWrite[I32],
    g_scalars: GMemReadWrite[F32],
    g_weights: GMemRead[F32],
    g_mask: GMemReadWrite[U32],
    g_prefix: GMemReadWrite[I32],
    g_scan: GMemRead[I32],
    g_bins: GMemReadWrite[I32],
    g_starts: GMemRead[I32],
    g_order: GMemReadWrite[I32],
    g_slot: GMemReadWrite[I32],
    g_coefficients: GMemRead[F32],
    g_loaded_fields: GMemRead[I32],
    jp_count: Int32,
    coefficients_count: Int32,
    mask_count: Int32,
    status_flag: GMemWrite[I32],
    solver_flag: GMemWrite[I32],
    mask_or: GMemWrite[U32],
    bins_add: GMemReadWrite[I32],
    centers_add: GMemReadWrite[F32],
    layered: Constexpr[bool],
    i: int | Integer,
    lane: int | Integer,
    pressure: Constexpr[bool],
) -> None:
    idx, n, m = (g_ids.load(i), g_n, g_n - 1)
    physical, x, y, z = grid_coords(idx, n, layered)
    if x < m and y < m and (z < m):
        cell = (x * m + y) * m + z
        slot = i if cutlass.const_expr(layered) else cell
        if g_centers.load(23 * slot) != 0.0:
            center, r, d, stiffness = local_arrays(4)
            lattice_pos(cell, m, g_h, center)
            for j in cutlass.range_constexpr(3):
                center[j] += 0.5 * g_h
            (total,) = local_arrays(1, (23,))
            total.fill(0.0)
            for k in cutlass.range(8):
                if x >= k >> 2 and y >= k >> 1 & 1 and (z >= k & 1):
                    b = cell - offset3(k, m)
                    for at in cutlass.range(
                        g_starts.load(b) + lane, g_starts.load(b + 1), 32
                    ):
                        p = g_order.load(at)
                        f = load_matrix(g_F, 9 * p)
                        jac, valid = _material(
                            g_workers,
                            g_offsets,
                            g_n,
                            g_count,
                            g_cap,
                            g_boundary,
                            g_has_bulk,
                            g_fem,
                            g_rigid_nodes,
                            g_h,
                            g_dt,
                            g_hardening,
                            g_gx,
                            g_gy,
                            g_gz,
                            g_x,
                            g_v,
                            g_F,
                            g_G,
                            g_mass,
                            g_vol,
                            g_jp,
                            g_centers,
                            g_grid_v,
                            g_force,
                            g_pos,
                            g_world_target,
                            g_velocity,
                            g_initial,
                            g_ids,
                            g_mapping,
                            g_layout,
                            g_ints,
                            g_status,
                            g_solver_status,
                            g_embedding,
                            g_mapped,
                            g_scalars,
                            g_weights,
                            g_mask,
                            g_prefix,
                            g_scan,
                            g_bins,
                            g_starts,
                            g_order,
                            g_slot,
                            g_coefficients,
                            g_loaded_fields,
                            jp_count,
                            coefficients_count,
                            mask_count,
                            status_flag,
                            solver_flag,
                            mask_or,
                            bins_add,
                            centers_add,
                            p,
                            f,
                            stiffness,
                        )
                        if valid and idx - physical == _layer(
                            g_offsets,
                            layered,
                            p,
                        ):
                            for j in cutlass.range_constexpr(3):
                                pos = g_x.load(3 * p + j)
                                u = pos / g_h - 0.5
                                r[j] = u - cutlass.Float32(cutlass.Int32(u))
                                d[j] = center[j] - pos
                            _deposit(
                                g_workers,
                                g_offsets,
                                g_n,
                                g_count,
                                g_cap,
                                g_boundary,
                                g_has_bulk,
                                g_fem,
                                g_rigid_nodes,
                                g_h,
                                g_dt,
                                g_hardening,
                                g_gx,
                                g_gy,
                                g_gz,
                                g_x,
                                g_v,
                                g_F,
                                g_G,
                                g_mass,
                                g_vol,
                                g_jp,
                                g_centers,
                                g_grid_v,
                                g_force,
                                g_pos,
                                g_world_target,
                                g_velocity,
                                g_initial,
                                g_ids,
                                g_mapping,
                                g_layout,
                                g_ints,
                                g_status,
                                g_solver_status,
                                g_embedding,
                                g_mapped,
                                g_scalars,
                                g_weights,
                                g_mask,
                                g_prefix,
                                g_scan,
                                g_bins,
                                g_starts,
                                g_order,
                                g_slot,
                                g_coefficients,
                                g_loaded_fields,
                                jp_count,
                                coefficients_count,
                                mask_count,
                                status_flag,
                                solver_flag,
                                mask_or,
                                bins_add,
                                centers_add,
                                p,
                                f,
                                jac,
                                stiffness,
                                shape(r, k),
                                d,
                                total,
                                0,
                                False,
                                pressure,
                            )
            for level in cutlass.range_constexpr(5):
                for j in cutlass.range_constexpr(1, 23):
                    total[j] += cute.arch.shuffle_sync_down(total[j], 16 >> level)
            if lane == 0:
                for j in cutlass.range_constexpr(1, 23):
                    g_centers.store(total[j], 23 * slot + j)


@common_kernel
@cute.jit
def _nodes(
    g_workers: Int32,
    g_offsets: GMemRead[I32],
    g_n: Int32,
    g_count: Int32,
    g_cap: Int32,
    g_boundary: Int32,
    g_has_bulk: Int32,
    g_fem: Int32,
    g_rigid_nodes: Int32,
    g_h: Float32,
    g_dt: Float32,
    g_hardening: Float32,
    g_gx: Float32,
    g_gy: Float32,
    g_gz: Float32,
    g_x: GMemReadWrite[F32],
    g_v: GMemReadWrite[F32],
    g_F: GMemReadWrite[F32],
    g_G: GMemReadWrite[F32],
    g_mass: GMemRead[F32],
    g_vol: GMemRead[F32],
    g_jp: GMemRead[F32],
    g_centers: GMemReadWrite[F32],
    g_grid_v: GMemReadWrite[F32],
    g_force: GMemRead[F32],
    g_pos: GMemReadWrite[F32],
    g_world_target: GMemReadWrite[F32],
    g_velocity: GMemReadWrite[F32],
    g_initial: GMemReadWrite[F32],
    g_ids: GMemReadWrite[I32],
    g_mapping: GMemReadWrite[I32],
    g_layout: GMemReadWrite[I32],
    g_ints: GMemReadWrite[I32],
    g_status: GMemReadWrite[I32],
    g_solver_status: GMemReadWrite[I32],
    g_embedding: GMemRead[I32],
    g_mapped: GMemReadWrite[I32],
    g_scalars: GMemReadWrite[F32],
    g_weights: GMemRead[F32],
    g_mask: GMemReadWrite[U32],
    g_prefix: GMemReadWrite[I32],
    g_scan: GMemRead[I32],
    g_bins: GMemReadWrite[I32],
    g_starts: GMemRead[I32],
    g_order: GMemReadWrite[I32],
    g_slot: GMemReadWrite[I32],
    g_coefficients: GMemRead[F32],
    g_loaded_fields: GMemRead[I32],
    jp_count: Int32,
    coefficients_count: Int32,
    mask_count: Int32,
    status_flag: GMemWrite[I32],
    solver_flag: GMemWrite[I32],
    mask_or: GMemWrite[U32],
    bins_add: GMemReadWrite[I32],
    centers_add: GMemReadWrite[F32],
    layered: Constexpr[bool],
    i: int | Integer,
) -> None:
    idx, n, m = (g_ids.load(i), g_n, g_n - 1)
    mass, free = (cutlass.Float32(0), cutlass.Boolean(False))
    v, q = local_arrays(2)
    v.fill(0.0)
    q.fill(0.0)
    gravity = (g_gx, g_gy, g_gz)
    if idx >= 0:
        physical, x, y, z = grid_coords(idx, n, layered)
        lattice_pos(physical, n, g_h, q)
        free = min(min(x, y), z) >= g_boundary and max(max(x, y), z) < n - g_boundary
        for j in cutlass.range_constexpr(8):
            b, c, d = (x - (j >> 2), y - (j >> 1 & 1), z - (j & 1))
            if b >= 0 and c >= 0 and (d >= 0) and (b < m) and (c < m) and (d < m):
                cell = (b * m + c) * m + d
                if cutlass.const_expr(layered):
                    cell = g_mapping.load(idx - offset3(j, n))
                if cell >= 0:
                    row = 23 * cell
                    mass += g_centers.load(row) * 0.125
                    for k in cutlass.range_constexpr(3):
                        s = g_centers.load(row + 2 + k)
                        for axis in cutlass.range_constexpr(3):
                            scale = 0.5 if cutlass.const_expr(j & 4 >> axis) else -0.5
                            s += g_centers.load(row + 5 + 3 * k + axis) * (scale * g_h)
                        v[k] += 0.125 * s
        if not mass > 0.0:
            status_flag.store(cutlass.Int32(512), 0)
        for k in cutlass.range_constexpr(3):
            v[k] = v[k] / max(mass, 1e-30) + g_dt * gravity[k]
            g_grid_v.store(v[k], 3 * i + k)
    g_ints.store(cutlass.Int32(free), g_ints.load(Field.particle_flags) + i)
    g_scalars.store(mass, g_ints.load(Field.particle_mass) + i)
    for k in cutlass.range_constexpr(3):
        g_pos.store(q[k], 3 * i + k)
        g_world_target.store(q[k], 3 * i + k)
        g_velocity.store(v[k] - g_dt * gravity[k] if free else 0.0, 3 * i + k)


@common_kernel
@cute.jit
def _surface(
    g_workers: Int32,
    g_offsets: GMemRead[I32],
    g_n: Int32,
    g_count: Int32,
    g_cap: Int32,
    g_boundary: Int32,
    g_has_bulk: Int32,
    g_fem: Int32,
    g_rigid_nodes: Int32,
    g_h: Float32,
    g_dt: Float32,
    g_hardening: Float32,
    g_gx: Float32,
    g_gy: Float32,
    g_gz: Float32,
    g_x: GMemReadWrite[F32],
    g_v: GMemReadWrite[F32],
    g_F: GMemReadWrite[F32],
    g_G: GMemReadWrite[F32],
    g_mass: GMemRead[F32],
    g_vol: GMemRead[F32],
    g_jp: GMemRead[F32],
    g_centers: GMemReadWrite[F32],
    g_grid_v: GMemReadWrite[F32],
    g_force: GMemRead[F32],
    g_pos: GMemReadWrite[F32],
    g_world_target: GMemReadWrite[F32],
    g_velocity: GMemReadWrite[F32],
    g_initial: GMemReadWrite[F32],
    g_ids: GMemReadWrite[I32],
    g_mapping: GMemReadWrite[I32],
    g_layout: GMemReadWrite[I32],
    g_ints: GMemReadWrite[I32],
    g_status: GMemReadWrite[I32],
    g_solver_status: GMemReadWrite[I32],
    g_embedding: GMemRead[I32],
    g_mapped: GMemReadWrite[I32],
    g_scalars: GMemReadWrite[F32],
    g_weights: GMemRead[F32],
    g_mask: GMemReadWrite[U32],
    g_prefix: GMemReadWrite[I32],
    g_scan: GMemRead[I32],
    g_bins: GMemReadWrite[I32],
    g_starts: GMemRead[I32],
    g_order: GMemReadWrite[I32],
    g_slot: GMemReadWrite[I32],
    g_coefficients: GMemRead[F32],
    g_loaded_fields: GMemRead[I32],
    jp_count: Int32,
    coefficients_count: Int32,
    mask_count: Int32,
    status_flag: GMemWrite[I32],
    solver_flag: GMemWrite[I32],
    mask_or: GMemWrite[U32],
    bins_add: GMemReadWrite[I32],
    centers_add: GMemReadWrite[F32],
    layered: Constexpr[bool],
    p: int | Integer,
    finish: Constexpr[bool],
) -> None:
    vertex = p + g_cap
    v, q = local_arrays(2)
    v.fill(0.0)
    live = cutlass.Boolean(False)
    flags = g_ints.load(Field.particle_flags)
    for j in cutlass.range_constexpr(4):
        at = 4 * p + j
        idx = g_embedding.load(at)
        w = g_weights.load(at)
        i = cutlass.Int32(-1)
        if cutlass.const_expr(finish):
            i = g_mapped.load(at)
        elif w != 0.0:
            i = g_mapping.load(
                _layer(
                    g_offsets,
                    layered,
                    p,
                )
                + idx
            )
        if cutlass.const_expr(not finish):
            g_mapped.store(i, at)
        if i >= 0:
            if cutlass.const_expr(finish):
                lattice_pos(idx, g_n, g_h, q)
                for k in cutlass.range_constexpr(3):
                    v[k] += w * (g_pos.load(3 * i + k) - q[k])
            elif g_ints.load(flags + i) != 0:
                live = cutlass.Boolean(True)
                for k in cutlass.range_constexpr(3):
                    v[k] += w * g_grid_v.load(3 * i + k)
    if cutlass.const_expr(finish):
        for k in cutlass.range_constexpr(3):
            initial = g_initial.load(3 * p + k)
            tol = max(2e-05 * g_h, 16 * 2 ** (-23) * (abs(initial) + g_h))
            if abs(g_pos.load(3 * vertex + k) - initial - v[k]) > tol:
                status_flag.store(cutlass.Int32(128), 0)
    else:
        g_ints.store(
            g_ints.load(flags + vertex) & ~1 | cutlass.Int32(live), flags + vertex
        )
        for k in cutlass.range_constexpr(3):
            g_initial.store(g_pos.load(3 * vertex + k), 3 * p + k)
            g_velocity.store(v[k] - g_dt * (g_gx, g_gy, g_gz)[k], 3 * vertex + k)


@common_kernel
@cute.jit
def _gather(
    g_workers: Int32,
    g_offsets: GMemRead[I32],
    g_n: Int32,
    g_count: Int32,
    g_cap: Int32,
    g_boundary: Int32,
    g_has_bulk: Int32,
    g_fem: Int32,
    g_rigid_nodes: Int32,
    g_h: Float32,
    g_dt: Float32,
    g_hardening: Float32,
    g_gx: Float32,
    g_gy: Float32,
    g_gz: Float32,
    g_x: GMemReadWrite[F32],
    g_v: GMemReadWrite[F32],
    g_F: GMemReadWrite[F32],
    g_G: GMemReadWrite[F32],
    g_mass: GMemRead[F32],
    g_vol: GMemRead[F32],
    g_jp: GMemRead[F32],
    g_centers: GMemReadWrite[F32],
    g_grid_v: GMemReadWrite[F32],
    g_force: GMemRead[F32],
    g_pos: GMemReadWrite[F32],
    g_world_target: GMemReadWrite[F32],
    g_velocity: GMemReadWrite[F32],
    g_initial: GMemReadWrite[F32],
    g_ids: GMemReadWrite[I32],
    g_mapping: GMemReadWrite[I32],
    g_layout: GMemReadWrite[I32],
    g_ints: GMemReadWrite[I32],
    g_status: GMemReadWrite[I32],
    g_solver_status: GMemReadWrite[I32],
    g_embedding: GMemRead[I32],
    g_mapped: GMemReadWrite[I32],
    g_scalars: GMemReadWrite[F32],
    g_weights: GMemRead[F32],
    g_mask: GMemReadWrite[U32],
    g_prefix: GMemReadWrite[I32],
    g_scan: GMemRead[I32],
    g_bins: GMemReadWrite[I32],
    g_starts: GMemRead[I32],
    g_order: GMemReadWrite[I32],
    g_slot: GMemReadWrite[I32],
    g_coefficients: GMemRead[F32],
    g_loaded_fields: GMemRead[I32],
    jp_count: Int32,
    coefficients_count: Int32,
    mask_count: Int32,
    status_flag: GMemWrite[I32],
    solver_flag: GMemWrite[I32],
    mask_or: GMemWrite[U32],
    bins_add: GMemReadWrite[I32],
    centers_add: GMemReadWrite[F32],
    layered: Constexpr[bool],
    p: int | Integer,
    pressure: Constexpr[bool],
) -> None:
    n, m = (g_n, g_n - 1)
    r, q = local_arrays(2)
    x = load_vector(g_x, 3 * p)
    base, valid = lattice(x, m, g_h, 0.5, r)
    if not valid:
        status_flag.store(cutlass.Int32(1), 0)
    else:
        bulk = g_has_bulk != 0
        if coefficients_count > 0:
            bulk = g_coefficients.load(4 * p) > 0.0
        gradient, updated = local_arrays(2, (3, 3))
        gradient.fill(0.0)
        (velocity,) = local_arrays(1)
        velocity.fill(0.0)
        if bulk:
            for c in cutlass.range_constexpr(8):
                w = shape(r, c)
                if w != 0.0:
                    start = (
                        23
                        * _cell_slot(
                            g_offsets,
                            g_n,
                            g_mapping,
                            layered,
                            p,
                            base + offset3(c, m),
                        )
                        + 2
                    )
                    for j in cutlass.range_constexpr(3):
                        if cutlass.const_expr(pressure):
                            velocity[j] += w * g_centers.load(start + j)
                        for k in cutlass.range_constexpr(3):
                            gradient[j, k] += w * g_centers.load(start + 3 + 3 * j + k)
        for k in cutlass.range_constexpr(3):
            q[k] = g_pos.load(3 * (g_cap + p) + k)
        if valid:
            if bulk:
                f = load_matrix(g_F, 9 * p)
                for j in cutlass.range_constexpr(3):
                    for k in cutlass.range_constexpr(3):
                        updated[j, k] = f[j, k]
                        for b in cutlass.range_constexpr(3):
                            updated[j, k] += g_dt * gradient[j, b] * f[b, k]
                for j in cutlass.range_constexpr(3):
                    for k in cutlass.range_constexpr(3):
                        g_F.store(updated[j, k], 9 * p + 3 * j + k)
                        g_G.store(gradient[j, k], 9 * p + 3 * j + k)
            use_grid = cutlass.Boolean(False)
            if cutlass.const_expr(pressure):
                use_grid = (
                    g_loaded_fields.load(
                        _layer(
                            g_offsets,
                            layered,
                            p,
                        )
                        // (n * n * n)
                    )
                    != 0
                )
            for k in cutlass.range_constexpr(3):
                if not (q[k] >= 0.5 * g_h and q[k] < (cutlass.Float32(m) - 0.5) * g_h):
                    status_flag.store(cutlass.Int32(2), 0)
                if not use_grid:
                    g_v.store((q[k] - x[k]) / g_dt, 3 * p + k)
                elif bulk:
                    g_v.store(velocity[k], 3 * p + k)
                g_x.store(q[k], 3 * p + k)


@aot_kernel("solver_mpm_transfer_transfer")
@variants(*(TransferSpec(*v) for v in VARIANTS))
class TransferKernel(CuteKernel[TransferSpec]):
    @classmethod
    def default_spec(cls) -> TransferSpec:
        return TransferSpec(0, False, False)

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="transfer",
            tensors=(
                SymbolicTensorSpec(
                    "offsets", "int32", (SymDim("offsets0"),), 4, "read"
                ),
                SymbolicTensorSpec("x", "float32", (SymDim("x0"),), 4, "readwrite"),
                SymbolicTensorSpec("v", "float32", (SymDim("v0"),), 4, "readwrite"),
                SymbolicTensorSpec("F", "float32", (SymDim("F0"),), 4, "readwrite"),
                SymbolicTensorSpec("G", "float32", (SymDim("G0"),), 4, "readwrite"),
                SymbolicTensorSpec("mass", "float32", (SymDim("mass0"),), 4, "read"),
                SymbolicTensorSpec("vol", "float32", (SymDim("vol0"),), 4, "read"),
                SymbolicTensorSpec("jp", "float32", (SymDim("jp0"),), 4, "read"),
                SymbolicTensorSpec(
                    "centers", "float32", (SymDim("centers0"),), 4, "readwrite"
                ),
                SymbolicTensorSpec(
                    "grid_v", "float32", (SymDim("grid_v0"),), 4, "readwrite"
                ),
                SymbolicTensorSpec("force", "float32", (SymDim("force0"),), 4, "read"),
                SymbolicTensorSpec("pos", "float32", (SymDim("pos0"),), 4, "readwrite"),
                SymbolicTensorSpec(
                    "world_target",
                    "float32",
                    (SymDim("world_target0"),),
                    4,
                    "readwrite",
                ),
                SymbolicTensorSpec(
                    "velocity", "float32", (SymDim("velocity0"),), 4, "readwrite"
                ),
                SymbolicTensorSpec(
                    "initial", "float32", (SymDim("initial0"),), 4, "readwrite"
                ),
                SymbolicTensorSpec("ids", "int32", (SymDim("ids0"),), 4, "readwrite"),
                SymbolicTensorSpec(
                    "mapping", "int32", (SymDim("mapping0"),), 4, "readwrite"
                ),
                SymbolicTensorSpec(
                    "layout", "int32", (SymDim("layout0"),), 4, "readwrite"
                ),
                SymbolicTensorSpec("ints", "int32", (SymDim("ints0"),), 4, "readwrite"),
                SymbolicTensorSpec(
                    "status", "int32", (SymDim("status0"),), 4, "readwrite"
                ),
                SymbolicTensorSpec(
                    "solver_status",
                    "int32",
                    (SymDim("solver_status0"),),
                    4,
                    "readwrite",
                ),
                SymbolicTensorSpec(
                    "embedding", "int32", (SymDim("embedding0"),), 4, "read"
                ),
                SymbolicTensorSpec(
                    "mapped", "int32", (SymDim("mapped0"),), 4, "readwrite"
                ),
                SymbolicTensorSpec(
                    "scalars", "float32", (SymDim("scalars0"),), 4, "readwrite"
                ),
                SymbolicTensorSpec(
                    "weights", "float32", (SymDim("weights0"),), 4, "read"
                ),
                SymbolicTensorSpec(
                    "mask", "uint32", (SymDim("mask0"),), 4, "readwrite"
                ),
                SymbolicTensorSpec(
                    "prefix", "int32", (SymDim("prefix0"),), 4, "readwrite"
                ),
                SymbolicTensorSpec("scan", "int32", (SymDim("scan0"),), 4, "read"),
                SymbolicTensorSpec("bins", "int32", (SymDim("bins0"),), 4, "readwrite"),
                SymbolicTensorSpec("starts", "int32", (SymDim("starts0"),), 4, "read"),
                SymbolicTensorSpec(
                    "order", "int32", (SymDim("order0"),), 4, "readwrite"
                ),
                SymbolicTensorSpec("slot", "int32", (SymDim("slot0"),), 4, "readwrite"),
                SymbolicTensorSpec(
                    "coefficients", "float32", (SymDim("coefficients0"),), 4, "read"
                ),
                SymbolicTensorSpec(
                    "loaded_fields", "int32", (SymDim("loaded_fields0"),), 4, "read"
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
        offsets: CuteTensorLike,
        n: Int32,
        count: Int32,
        cap: Int32,
        boundary: Int32,
        has_bulk: Int32,
        fem: Int32,
        rigid_nodes: Int32,
        h: Float32,
        dt: Float32,
        hardening: Float32,
        gx: Float32,
        gy: Float32,
        gz: Float32,
        x: CuteTensorLike,
        v: CuteTensorLike,
        F: CuteTensorLike,
        G: CuteTensorLike,
        mass: CuteTensorLike,
        vol: CuteTensorLike,
        jp: CuteTensorLike,
        centers: Addressable,
        grid_v: CuteTensorLike,
        force: CuteTensorLike,
        pos: CuteTensorLike,
        world_target: CuteTensorLike,
        velocity: CuteTensorLike,
        initial: CuteTensorLike,
        ids: CuteTensorLike,
        mapping: CuteTensorLike,
        layout: CuteTensorLike,
        ints: CuteTensorLike,
        status: Addressable,
        solver_status: Addressable,
        embedding: CuteTensorLike,
        mapped: CuteTensorLike,
        scalars: CuteTensorLike,
        weights: CuteTensorLike,
        mask: Addressable,
        prefix: CuteTensorLike,
        scan: CuteTensorLike,
        bins: Addressable,
        starts: CuteTensorLike,
        order: CuteTensorLike,
        slot: CuteTensorLike,
        coefficients: CuteTensorLike,
        loaded_fields: CuteTensorLike,
        stream: CuteStreamLike,
    ) -> None:
        offsets_view: GMemRead[I32] = GMemRead(offsets, alignment_bytes=4)
        x_view: GMemReadWrite[F32] = GMemReadWrite(x, alignment_bytes=4)
        v_view: GMemReadWrite[F32] = GMemReadWrite(v, alignment_bytes=4)
        F_view: GMemReadWrite[F32] = GMemReadWrite(F, alignment_bytes=4)
        G_view: GMemReadWrite[F32] = GMemReadWrite(G, alignment_bytes=4)
        mass_view: GMemRead[F32] = GMemRead(mass, alignment_bytes=4)
        vol_view: GMemRead[F32] = GMemRead(vol, alignment_bytes=4)
        jp_view: GMemRead[F32] = GMemRead(jp, alignment_bytes=4)
        centers_view: GMemReadWrite[F32] = GMemReadWrite(centers, alignment_bytes=4)
        grid_v_view: GMemReadWrite[F32] = GMemReadWrite(grid_v, alignment_bytes=4)
        force_view: GMemRead[F32] = GMemRead(force, alignment_bytes=4)
        pos_view: GMemReadWrite[F32] = GMemReadWrite(pos, alignment_bytes=4)
        world_target_view: GMemReadWrite[F32] = GMemReadWrite(
            world_target, alignment_bytes=4
        )
        velocity_view: GMemReadWrite[F32] = GMemReadWrite(velocity, alignment_bytes=4)
        initial_view: GMemReadWrite[F32] = GMemReadWrite(initial, alignment_bytes=4)
        ids_view: GMemReadWrite[I32] = GMemReadWrite(ids, alignment_bytes=4)
        mapping_view: GMemReadWrite[I32] = GMemReadWrite(mapping, alignment_bytes=4)
        layout_view: GMemReadWrite[I32] = GMemReadWrite(layout, alignment_bytes=4)
        ints_view: GMemReadWrite[I32] = GMemReadWrite(ints, alignment_bytes=4)
        status_view: GMemReadWrite[I32] = GMemReadWrite(status, alignment_bytes=4)
        solver_status_view: GMemReadWrite[I32] = GMemReadWrite(
            solver_status, alignment_bytes=4
        )
        embedding_view: GMemRead[I32] = GMemRead(embedding, alignment_bytes=4)
        mapped_view: GMemReadWrite[I32] = GMemReadWrite(mapped, alignment_bytes=4)
        scalars_view: GMemReadWrite[F32] = GMemReadWrite(scalars, alignment_bytes=4)
        weights_view: GMemRead[F32] = GMemRead(weights, alignment_bytes=4)
        mask_view: GMemReadWrite[U32] = GMemReadWrite(mask, alignment_bytes=4)
        prefix_view: GMemReadWrite[I32] = GMemReadWrite(prefix, alignment_bytes=4)
        scan_view: GMemRead[I32] = GMemRead(scan, alignment_bytes=4)
        bins_view: GMemReadWrite[I32] = GMemReadWrite(bins, alignment_bytes=4)
        starts_view: GMemRead[I32] = GMemRead(starts, alignment_bytes=4)
        order_view: GMemReadWrite[I32] = GMemReadWrite(order, alignment_bytes=4)
        slot_view: GMemReadWrite[I32] = GMemReadWrite(slot, alignment_bytes=4)
        coefficients_view: GMemRead[F32] = GMemRead(coefficients, alignment_bytes=4)
        loaded_fields_view: GMemRead[I32] = GMemRead(loaded_fields, alignment_bytes=4)
        status_component = AtomicFlags(self.spec, status.iterator)
        solver_component = AtomicFlags(self.spec, solver_status.iterator)
        mask_component = OrBits(self.spec, mask.iterator)
        bins_component = AddInt(self.spec, bins.iterator)
        centers_component = AddFloat(self.spec, centers.iterator)
        self.kernel(
            workers,
            offsets_view,
            n,
            count,
            cap,
            boundary,
            has_bulk,
            fem,
            rigid_nodes,
            h,
            dt,
            hardening,
            gx,
            gy,
            gz,
            x_view,
            v_view,
            F_view,
            G_view,
            mass_view,
            vol_view,
            jp_view,
            centers_view,
            grid_v_view,
            force_view,
            pos_view,
            world_target_view,
            velocity_view,
            initial_view,
            ids_view,
            mapping_view,
            layout_view,
            ints_view,
            status_view,
            solver_status_view,
            embedding_view,
            mapped_view,
            scalars_view,
            weights_view,
            mask_view,
            prefix_view,
            scan_view,
            bins_view,
            starts_view,
            order_view,
            slot_view,
            coefficients_view,
            loaded_fields_view,
            cute.size(jp, mode=[0]),
            cute.size(coefficients, mode=[0]),
            cute.size(mask, mode=[0]),
            status_component,
            solver_component,
            mask_component,
            bins_component,
            centers_component,
        ).launch(grid=(workers, 1, 1), block=(128, 1, 1), stream=stream)

    @cute.kernel
    def kernel(
        self,
        g_workers: Int32,
        g_offsets: GMemRead[I32],
        g_n: Int32,
        g_count: Int32,
        g_cap: Int32,
        g_boundary: Int32,
        g_has_bulk: Int32,
        g_fem: Int32,
        g_rigid_nodes: Int32,
        g_h: Float32,
        g_dt: Float32,
        g_hardening: Float32,
        g_gx: Float32,
        g_gy: Float32,
        g_gz: Float32,
        g_x: GMemReadWrite[F32],
        g_v: GMemReadWrite[F32],
        g_F: GMemReadWrite[F32],
        g_G: GMemReadWrite[F32],
        g_mass: GMemRead[F32],
        g_vol: GMemRead[F32],
        g_jp: GMemRead[F32],
        g_centers: GMemReadWrite[F32],
        g_grid_v: GMemReadWrite[F32],
        g_force: GMemRead[F32],
        g_pos: GMemReadWrite[F32],
        g_world_target: GMemReadWrite[F32],
        g_velocity: GMemReadWrite[F32],
        g_initial: GMemReadWrite[F32],
        g_ids: GMemReadWrite[I32],
        g_mapping: GMemReadWrite[I32],
        g_layout: GMemReadWrite[I32],
        g_ints: GMemReadWrite[I32],
        g_status: GMemReadWrite[I32],
        g_solver_status: GMemReadWrite[I32],
        g_embedding: GMemRead[I32],
        g_mapped: GMemReadWrite[I32],
        g_scalars: GMemReadWrite[F32],
        g_weights: GMemRead[F32],
        g_mask: GMemReadWrite[U32],
        g_prefix: GMemReadWrite[I32],
        g_scan: GMemRead[I32],
        g_bins: GMemReadWrite[I32],
        g_starts: GMemRead[I32],
        g_order: GMemReadWrite[I32],
        g_slot: GMemReadWrite[I32],
        g_coefficients: GMemRead[F32],
        g_loaded_fields: GMemRead[I32],
        jp_count: Int32,
        coefficients_count: Int32,
        mask_count: Int32,
        status_component: AtomicFlags[TransferSpec],
        solver_component: AtomicFlags[TransferSpec],
        mask_component: OrBits,
        bins_component: AddInt,
        centers_component: AddFloat,
    ) -> None:
        status_flag: GMemWrite[I32] = GMemWrite(status_component, alignment_bytes=4)
        solver_flag: GMemWrite[I32] = GMemWrite(solver_component, alignment_bytes=4)
        mask_or: GMemWrite[U32] = GMemWrite(mask_component, alignment_bytes=4)
        bins_add: GMemReadWrite[I32] = GMemReadWrite(bins_component, alignment_bytes=4)
        centers_add: GMemReadWrite[F32] = GMemReadWrite(
            centers_component, alignment_bytes=4
        )
        stage = cutlass.const_expr(self.spec.stage)
        pressure = cutlass.const_expr(self.spec.pressure)
        layered = cutlass.const_expr(self.spec.layered)
        tid = cute.arch.block_idx()[0] * 128 + cute.arch.thread_idx()[0]
        step = g_workers * 128
        m = g_n - 1
        if cutlass.const_expr(stage == 0):
            for p in cutlass.range(tid, g_count, step):
                for k in cutlass.range_constexpr(3):
                    g_v.store(
                        g_v.load(3 * p + k)
                        + g_dt * g_force.load(3 * (g_cap + p) + k) / g_mass.load(p),
                        3 * p + k,
                    )
            for i in cutlass.range(tid, g_cap, step):
                idx = g_ids.load(i)
                g_ids.store(-1, i)
                if idx >= 0:
                    u, b, c = (idx // (g_n * g_n), idx // g_n % g_n, idx % g_n)
                    g_mapping.store(-1, idx)
                    if cutlass.const_expr(layered):
                        for j in cutlass.range_constexpr(23):
                            g_centers.store(0.0, 23 * i + j)
                    elif u < m and b < m and (c < m):
                        cell = (u * m + b) * m + c
                        for j in cutlass.range_constexpr(23):
                            g_centers.store(0.0, 23 * cell + j)
        elif cutlass.const_expr(stage in (1, 2)):
            for p in cutlass.range(tid, g_count, step):
                _scatter(
                    g_workers,
                    g_offsets,
                    g_n,
                    g_count,
                    g_cap,
                    g_boundary,
                    g_has_bulk,
                    g_fem,
                    g_rigid_nodes,
                    g_h,
                    g_dt,
                    g_hardening,
                    g_gx,
                    g_gy,
                    g_gz,
                    g_x,
                    g_v,
                    g_F,
                    g_G,
                    g_mass,
                    g_vol,
                    g_jp,
                    g_centers,
                    g_grid_v,
                    g_force,
                    g_pos,
                    g_world_target,
                    g_velocity,
                    g_initial,
                    g_ids,
                    g_mapping,
                    g_layout,
                    g_ints,
                    g_status,
                    g_solver_status,
                    g_embedding,
                    g_mapped,
                    g_scalars,
                    g_weights,
                    g_mask,
                    g_prefix,
                    g_scan,
                    g_bins,
                    g_starts,
                    g_order,
                    g_slot,
                    g_coefficients,
                    g_loaded_fields,
                    jp_count,
                    coefficients_count,
                    mask_count,
                    status_flag,
                    solver_flag,
                    mask_or,
                    bins_add,
                    centers_add,
                    layered,
                    p,
                    stage == 1,
                    pressure,
                )
        elif cutlass.const_expr(stage == 3):
            for i in cutlass.range(tid, mask_count, step):
                g_prefix.store(cutlass.Int32(cute.arch.popc(g_mask.load(i))), i + 1)
        elif cutlass.const_expr(stage == 4):
            if tid == 0:
                if g_status.load(0) & 8192 != 0:
                    solver_flag.store(cutlass.Int32(1), 0 + 2)
                live = g_scan.load(mask_count)
                if live > g_cap:
                    status_flag.store(cutlass.Int32(512), 0)
                    solver_flag.store(cutlass.Int32(64), 0 + 2)
                g_layout.store(min(live, g_cap), 0)
                g_layout.store(min(live, g_cap) + g_fem, 1)
                g_layout.store(min(live, g_cap) + g_fem + g_rigid_nodes, 2)
            for i in cutlass.range(tid, mask_count, step):
                word, rank = (g_mask.load(i), g_scan.load(i))
                while word != 0 and rank < g_cap:
                    idx = 32 * i + cutlass.Int32(
                        31 - cute.arch.clz(word & cutlass.Uint32(0) - word)
                    )
                    g_ids.store(idx, rank)
                    g_mapping.store(rank, idx)
                    rank += 1
                    word &= word - cutlass.Uint32(1)
        elif cutlass.const_expr(stage == 5):
            for p in cutlass.range(tid, g_count, step):
                if g_slot.load(p) >= 0:
                    (r,) = local_arrays(1)
                    base, valid = lattice(load_vector(g_x, 3 * p), m, g_h, 0.5, r)
                    if valid:
                        g_order.store(p, g_starts.load(base) + g_slot.load(p))
        elif cutlass.const_expr(stage == 6):
            for i in cutlass.range(tid // 32, g_layout.load(0), step // 32):
                _gather_centers(
                    g_workers,
                    g_offsets,
                    g_n,
                    g_count,
                    g_cap,
                    g_boundary,
                    g_has_bulk,
                    g_fem,
                    g_rigid_nodes,
                    g_h,
                    g_dt,
                    g_hardening,
                    g_gx,
                    g_gy,
                    g_gz,
                    g_x,
                    g_v,
                    g_F,
                    g_G,
                    g_mass,
                    g_vol,
                    g_jp,
                    g_centers,
                    g_grid_v,
                    g_force,
                    g_pos,
                    g_world_target,
                    g_velocity,
                    g_initial,
                    g_ids,
                    g_mapping,
                    g_layout,
                    g_ints,
                    g_status,
                    g_solver_status,
                    g_embedding,
                    g_mapped,
                    g_scalars,
                    g_weights,
                    g_mask,
                    g_prefix,
                    g_scan,
                    g_bins,
                    g_starts,
                    g_order,
                    g_slot,
                    g_coefficients,
                    g_loaded_fields,
                    jp_count,
                    coefficients_count,
                    mask_count,
                    status_flag,
                    solver_flag,
                    mask_or,
                    bins_add,
                    centers_add,
                    layered,
                    i,
                    tid % 32,
                    pressure,
                )
        elif cutlass.const_expr(stage == 7):
            for i in cutlass.range(tid, g_cap, step):
                _nodes(
                    g_workers,
                    g_offsets,
                    g_n,
                    g_count,
                    g_cap,
                    g_boundary,
                    g_has_bulk,
                    g_fem,
                    g_rigid_nodes,
                    g_h,
                    g_dt,
                    g_hardening,
                    g_gx,
                    g_gy,
                    g_gz,
                    g_x,
                    g_v,
                    g_F,
                    g_G,
                    g_mass,
                    g_vol,
                    g_jp,
                    g_centers,
                    g_grid_v,
                    g_force,
                    g_pos,
                    g_world_target,
                    g_velocity,
                    g_initial,
                    g_ids,
                    g_mapping,
                    g_layout,
                    g_ints,
                    g_status,
                    g_solver_status,
                    g_embedding,
                    g_mapped,
                    g_scalars,
                    g_weights,
                    g_mask,
                    g_prefix,
                    g_scan,
                    g_bins,
                    g_starts,
                    g_order,
                    g_slot,
                    g_coefficients,
                    g_loaded_fields,
                    jp_count,
                    coefficients_count,
                    mask_count,
                    status_flag,
                    solver_flag,
                    mask_or,
                    bins_add,
                    centers_add,
                    layered,
                    i,
                )
        elif cutlass.const_expr(stage in (8, 9)):
            for p in cutlass.range(tid, max(g_cap, g_count), step):
                if cutlass.const_expr(stage == 9):
                    if p < g_layout.load(0):
                        idx = g_ids.load(p)
                        if idx >= 0:
                            old = g_ints.load(Field.old_q) + 3 * p
                            for j in cutlass.range_constexpr(3):
                                g_grid_v.store(
                                    (g_pos.load(3 * p + j) - g_scalars.load(old + j))
                                    / g_dt,
                                    3 * p + j,
                                )
                    if p == 0 and g_solver_status.load(2) != 0:
                        status_flag.store(cutlass.Int32(256), 0)
                if p < g_count:
                    _surface(
                        g_workers,
                        g_offsets,
                        g_n,
                        g_count,
                        g_cap,
                        g_boundary,
                        g_has_bulk,
                        g_fem,
                        g_rigid_nodes,
                        g_h,
                        g_dt,
                        g_hardening,
                        g_gx,
                        g_gy,
                        g_gz,
                        g_x,
                        g_v,
                        g_F,
                        g_G,
                        g_mass,
                        g_vol,
                        g_jp,
                        g_centers,
                        g_grid_v,
                        g_force,
                        g_pos,
                        g_world_target,
                        g_velocity,
                        g_initial,
                        g_ids,
                        g_mapping,
                        g_layout,
                        g_ints,
                        g_status,
                        g_solver_status,
                        g_embedding,
                        g_mapped,
                        g_scalars,
                        g_weights,
                        g_mask,
                        g_prefix,
                        g_scan,
                        g_bins,
                        g_starts,
                        g_order,
                        g_slot,
                        g_coefficients,
                        g_loaded_fields,
                        jp_count,
                        coefficients_count,
                        mask_count,
                        status_flag,
                        solver_flag,
                        mask_or,
                        bins_add,
                        centers_add,
                        layered,
                        p,
                        stage == 9,
                    )
        elif cutlass.const_expr(stage == 10):
            for p in cutlass.range(tid, g_count, step):
                if g_status.load(0) == 0:
                    _gather(
                        g_workers,
                        g_offsets,
                        g_n,
                        g_count,
                        g_cap,
                        g_boundary,
                        g_has_bulk,
                        g_fem,
                        g_rigid_nodes,
                        g_h,
                        g_dt,
                        g_hardening,
                        g_gx,
                        g_gy,
                        g_gz,
                        g_x,
                        g_v,
                        g_F,
                        g_G,
                        g_mass,
                        g_vol,
                        g_jp,
                        g_centers,
                        g_grid_v,
                        g_force,
                        g_pos,
                        g_world_target,
                        g_velocity,
                        g_initial,
                        g_ids,
                        g_mapping,
                        g_layout,
                        g_ints,
                        g_status,
                        g_solver_status,
                        g_embedding,
                        g_mapped,
                        g_scalars,
                        g_weights,
                        g_mask,
                        g_prefix,
                        g_scan,
                        g_bins,
                        g_starts,
                        g_order,
                        g_slot,
                        g_coefficients,
                        g_loaded_fields,
                        jp_count,
                        coefficients_count,
                        mask_count,
                        status_flag,
                        solver_flag,
                        mask_or,
                        bins_add,
                        centers_add,
                        layered,
                        p,
                        pressure,
                    )
        elif cutlass.const_expr(stage == 11):
            for t in cutlass.range(tid, g_count * 32, step):
                p, lane = (t // 32, t % 32)
                (r,) = local_arrays(1)
                base, valid = lattice(load_vector(g_x, 3 * p), m, g_h, 0.5, r)
                if valid and lane < 27:
                    live = cutlass.Boolean(True)
                    for j in cutlass.range_constexpr(3):
                        if lane // (9, 3, 1)[j] % 3 == 2:
                            live = live and r[j] > 0.0
                    if live:
                        idx = _layer(
                            g_offsets,
                            layered,
                            p,
                        ) + stencil_node(base, g_n, lane)
                        mask_or.store(cutlass.Uint32(1) << idx % 32, 0 + idx // 32)
