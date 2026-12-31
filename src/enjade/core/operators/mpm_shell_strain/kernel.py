"""Shell and beam resultants on the APIC grid."""

from __future__ import annotations

from cutlass.base_dsl.typing import Constexpr
from cutlass.cute import Float, Float32, Int32, Integer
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
from kCuteDSL.types import F32, I32, CuteStreamLike, CuteTensorLike

from enjade.backend.device.components import AtomicFlags
from enjade.backend.device.spec import Addressable
from enjade.backend.math.common import cross, dot
from enjade.backend.math.spec import LocalTensor
from enjade.backend.views.common import local_arrays
from enjade.core.fields.spec import SHELL_ROWS
from enjade.core.operators.mpm_shell_strain.components import VectorAdd
from enjade.core.operators.mpm_shell_strain.spec import StrainSpec
from enjade.core.operators.mpm_stencil.common import (
    fluctuation,
    lattice,
    lattice_pos,
    warp_sum,
)


@common_kernel
@cute.jit
def load_read_vector(x: GMemRead[F32], offset: int | Integer):
    (v,) = local_arrays(1)
    for j in cutlass.range_constexpr(3):
        v[j] = x.load(offset + j)
    return v


@common_kernel
@cute.jit
def load_rw_vector(x: GMemReadWrite[F32], offset: int | Integer):
    (v,) = local_arrays(1)
    for j in cutlass.range_constexpr(3):
        v[j] = x.load(offset + j)
    return v


@common_kernel
@cute.jit
def _length(v: LocalTensor):
    return cute.math.sqrt(max(dot(v, v), 1e-24))


@common_kernel
@cute.jit
def _log_factor(axis: LocalTensor, cosine: float | Float):
    sine = _length(axis)
    ratio = cute.math.atan2(sine, cosine) / sine
    dr = cutlass.Float32(-1.0 / 3)
    if sine > 0.001:
        dr = (cosine * ratio - 1) / (sine * sine)
    return (ratio, dr)


@common_kernel
@cute.jit
def _axes(
    a: LocalTensor, b: LocalTensor, u: LocalTensor, v: LocalTensor, t: LocalTensor
):
    cross(a, b, t)
    length = _length(t)
    for k in cutlass.range_constexpr(3):
        t[k] /= length
    cross(b, t, u)
    for k in cutlass.range_constexpr(3):
        u[k] += a[k]
    r = _length(u)
    for k in cutlass.range_constexpr(3):
        u[k] /= r
    cross(t, u, v)
    return length


@common_kernel
@cute.jit
def _basis(
    g_workers: Int32,
    g_x: GMemRead[F32],
    g_velocity: GMemReadWrite[F32],
    g_frame: GMemReadWrite[F32],
    g_drift: GMemReadWrite[F32],
    g_omega: GMemReadWrite[F32],
    g_torque: GMemRead[F32],
    g_velocity_gradient: GMemReadWrite[F32],
    g_mass: GMemRead[F32],
    g_volume: GMemRead[F32],
    g_ids: GMemRead[I32],
    g_mapped: GMemRead[I32],
    g_normals: GMemReadWrite[F32],
    g_weights: GMemRead[F32],
    g_pos: GMemRead[F32],
    g_history: GMemReadWrite[F32],
    g_plastic: GMemReadWrite[F32],
    g_load: GMemRead[F32],
    g_cells: GMemReadWrite[I32],
    g_tangent: GMemReadWrite[F32],
    g_rhs: GMemReadWrite[F32],
    g_inv: GMemReadWrite[F32],
    g_status: GMemReadWrite[I32],
    g_dt: Float32,
    g_width: Int32,
    g_n: Int32,
    g_h: Float32,
    g_young: Float32,
    g_nu: Float32,
    g_thickness: Float32,
    g_yield_ratio: Float32,
    volume_count: Int32,
    status_flag: GMemWrite[I32],
    normals_add: GMemWrite[F32],
    rhs_add: GMemWrite[F32],
    inv_add: GMemWrite[F32],
    p: int | Integer,
    lane: int | Integer,
    u: LocalTensor,
    v: LocalTensor,
    director: LocalTensor,
    coeff: LocalTensor,
    coord: LocalTensor,
    rod: Constexpr[bool],
):
    r, b, d, step, second = local_arrays(5)
    lattice(load_read_vector(g_x, 3 * p), g_n - 1, g_h, 0.5, r)
    slot = min(lane, 26)
    node = g_cells.load(32 * p + lane)
    for j in cutlass.range_constexpr(3):
        stride = (
            9 if cutlass.const_expr(j == 0) else 3 if cutlass.const_expr(j == 1) else 1
        )
        digit = slot // stride % 3
        coord[j] = (cutlass.Float32(digit) - 0.5 - r[j]) / cute.math.sqrt(
            0.25 + r[j] * (1 - r[j])
        )
        left = slot - digit * stride
        lo = cute.arch.shuffle_sync(node, left)
        hi = cute.arch.shuffle_sync(node, left + 2 * stride)
        inv = 1.0 / g_h if lo >= 0 and hi >= 0 else cutlass.Float32(0)
        b[j] = 0.5
        d[j] = (1.0 - 2.0 * r[j]) / g_h
        second[j] = -2.0 * inv / g_h
        step[j] = 0.0
        if digit != 1:
            sign = cutlass.Float32(digit - 1)
            b[j] = 0.5 * (r[j] if digit == 2 else 1.0 - r[j])
            d[j] = 2.0 * sign * b[j] / g_h
            second[j] = inv / g_h
            step[j] = 0.5 * sign * inv
    coeff.fill(0.0)
    for j in cutlass.range_constexpr(3):
        w = d[j] * b[(j + 1) % 3] * b[(j + 2) % 3]
        coeff[6 + j] = w
        coeff[0] += w * u[j]
        coeff[1] += w * v[j]
        coeff[5] += w * director[j]
        for k in cutlass.range_constexpr(3):
            if cutlass.const_expr(j == k):
                hess = second[j] * b[(j + 1) % 3] * b[(j + 2) % 3]
            else:
                hess = d[j] * step[k] * b[3 - j - k]
            if cutlass.const_expr(rod):
                coeff[2] += hess * director[j] * u[k]
                coeff[3] += hess * director[j] * v[k]
            else:
                coeff[2] += hess * (u[j] * u[k] + v[j] * v[k])
                coeff[3] += hess * (u[j] * u[k] - v[j] * v[k])
                coeff[4] += hess * (u[j] * v[k] + v[j] * u[k])
    w = cutlass.Float32(0)
    if node >= 0:
        for j in cutlass.range_constexpr(4):
            if g_mapped.load(4 * p + j) == node:
                w += g_weights.load(4 * p + j)
    else:
        coeff.fill(0.0)
    return (node, w, b[0] * b[1] * b[2] if node >= 0 else cutlass.Float32(0))


@common_kernel
@cute.jit
def _mode(
    g_workers: Int32,
    g_x: GMemRead[F32],
    g_velocity: GMemReadWrite[F32],
    g_frame: GMemReadWrite[F32],
    g_drift: GMemReadWrite[F32],
    g_omega: GMemReadWrite[F32],
    g_torque: GMemRead[F32],
    g_velocity_gradient: GMemReadWrite[F32],
    g_mass: GMemRead[F32],
    g_volume: GMemRead[F32],
    g_ids: GMemRead[I32],
    g_mapped: GMemRead[I32],
    g_normals: GMemReadWrite[F32],
    g_weights: GMemRead[F32],
    g_pos: GMemRead[F32],
    g_history: GMemReadWrite[F32],
    g_plastic: GMemReadWrite[F32],
    g_load: GMemRead[F32],
    g_cells: GMemReadWrite[I32],
    g_tangent: GMemReadWrite[F32],
    g_rhs: GMemReadWrite[F32],
    g_inv: GMemReadWrite[F32],
    g_status: GMemReadWrite[I32],
    g_dt: Float32,
    g_width: Int32,
    g_n: Int32,
    g_h: Float32,
    g_young: Float32,
    g_nu: Float32,
    g_thickness: Float32,
    g_yield_ratio: Float32,
    volume_count: Int32,
    status_flag: GMemWrite[I32],
    normals_add: GMemWrite[F32],
    rhs_add: GMemWrite[F32],
    inv_add: GMemWrite[F32],
    commit: Constexpr[int],
    p: int | Integer,
    lane: int | Integer,
    mode: Constexpr[int],
    value: float | Float,
    fraction: float | Float,
    stiffness: float | Float,
    grad: LocalTensor,
    force: LocalTensor,
    diag: LocalTensor,
):
    index = 6 * p + mode
    trial = value
    if cutlass.const_expr(mode < 6):
        lane_active = g_yield_ratio > 0.0
        if lane_active:
            trial -= g_plastic.load(index)
    if cutlass.const_expr(commit):
        if cutlass.const_expr(mode < 6):
            lane_active = lane == 0 and g_status.load(0) == 0
            if lane_active:
                g_history.store(value, index)
                if g_yield_ratio > 0.0:
                    g_plastic.store(
                        g_plastic.load(index) + (1.0 - fraction) * trial, index
                    )
    else:
        scale = stiffness * fraction
        root = cute.math.sqrt(scale)
        for k in cutlass.range_constexpr(3):
            g_tangent.store(
                root * grad[k],
                32 * ((3 * SHELL_ROWS + 5) * p + 3 * mode) + 3 * lane + k,
            )
            force[k] -= scale * trial * grad[k]
            for j in cutlass.range_constexpr(3):
                diag[k, j] += scale * grad[k] * grad[j]


@common_kernel
@cute.jit
def _rotation(
    g_workers: Int32,
    g_x: GMemRead[F32],
    g_velocity: GMemReadWrite[F32],
    g_frame: GMemReadWrite[F32],
    g_drift: GMemReadWrite[F32],
    g_omega: GMemReadWrite[F32],
    g_torque: GMemRead[F32],
    g_velocity_gradient: GMemReadWrite[F32],
    g_mass: GMemRead[F32],
    g_volume: GMemRead[F32],
    g_ids: GMemRead[I32],
    g_mapped: GMemRead[I32],
    g_normals: GMemReadWrite[F32],
    g_weights: GMemRead[F32],
    g_pos: GMemRead[F32],
    g_history: GMemReadWrite[F32],
    g_plastic: GMemReadWrite[F32],
    g_load: GMemRead[F32],
    g_cells: GMemReadWrite[I32],
    g_tangent: GMemReadWrite[F32],
    g_rhs: GMemReadWrite[F32],
    g_inv: GMemReadWrite[F32],
    g_status: GMemReadWrite[I32],
    g_dt: Float32,
    g_width: Int32,
    g_n: Int32,
    g_h: Float32,
    g_young: Float32,
    g_nu: Float32,
    g_thickness: Float32,
    g_yield_ratio: Float32,
    volume_count: Int32,
    status_flag: GMemWrite[I32],
    normals_add: GMemWrite[F32],
    rhs_add: GMemWrite[F32],
    inv_add: GMemWrite[F32],
    commit: Constexpr[int],
    p: int | Integer,
    lane: int | Integer,
    u: LocalTensor,
    v: LocalTensor,
    n: LocalTensor,
    d: LocalTensor,
    area: float | Float,
    lu: float | Float,
    lv: float | Float,
    cosine: float | Float,
    coeff: LocalTensor,
    dx: LocalTensor,
    force: LocalTensor,
    diag: LocalTensor,
):
    slope, theta = local_arrays(2)
    for k in cutlass.range_constexpr(3):
        slope[k] = d[k] + warp_sum(dx[k] * coeff[5], lane)
    radius = _length(slope)
    for k in cutlass.range_constexpr(3):
        slope[k] /= radius
    cross(d, slope, theta)
    ct = dot(d, slope)
    alpha, dalpha = _log_factor(theta, ct)
    for k in cutlass.range_constexpr(3):
        theta[k] *= alpha
    inertia = g_mass.load(p) * g_thickness * g_thickness / (12 * g_dt * g_dt)
    shear = g_young * g_volume.load(p) / (2 * (1 + g_nu))
    axis, angular, rhs, grad = local_arrays(4)
    cross(d, n, axis)
    ratio, dr = _log_factor(axis, dot(d, n))
    for k in cutlass.range_constexpr(3):
        rhs[k] = inertia * g_dt * g_omega.load(3 * p + k) + g_torque.load(3 * p + k)
    spin = dot(d, rhs)
    for k in cutlass.range_constexpr(3):
        rhs[k] -= spin * d[k]
    if cutlass.const_expr(commit):
        if lane == 0 and g_status.load(0) == 0:
            (delta,) = local_arrays(1)
            cross(theta, d, delta)
            t = _length(theta)
            cos_t, sinc = (cute.math.cos(t), cute.math.sin(t) / t)
            for k in cutlass.range_constexpr(3):
                delta[k] = cos_t * d[k] + sinc * delta[k]
            length = _length(delta)
            for k in cutlass.range_constexpr(3):
                d[k] = delta[k] / length
                g_frame.store(d[k], 9 * p + 3 * k + 2)
                g_omega.store(theta[k] / g_dt, 3 * p + k)
        (gradient,) = local_arrays(1, (3, 3))
        for j in cutlass.range_constexpr(3):
            for k in cutlass.range_constexpr(3):
                gradient[j, k] = warp_sum(dx[j] * coeff[6 + k], lane) / g_dt
        if lane == 0 and g_status.load(0) == 0:
            (rate,) = local_arrays(1)
            cross(load_rw_vector(g_omega, 3 * p), d, rate)
            dual = dot(n, d)
            if abs(area * dual) > 1e-08:
                for j in cutlass.range_constexpr(3):
                    change = (rate[j] - dot(gradient[j, None], d)) / dual
                    for k in cutlass.range_constexpr(3):
                        g_velocity_gradient.store(
                            gradient[j, k] + change * n[k], 9 * p + 3 * j + k
                        )
            else:
                status_flag.store(cutlass.Int32(4), 0)
    else:
        dn, change = local_arrays(2)
        for k in cutlass.range_constexpr(3):
            dn[k] = -(
                coeff[0] * (u[k] - cosine * v[k]) / lu
                + coeff[1] * (v[k] - cosine * u[k]) / lv
            )
            dn[k] /= max(1.0 - cosine * cosine, 1e-10)
        cross(d, dn, change)
        for j in cutlass.range_constexpr(3):
            angular.fill(0.0)
            angular[(j + 1) % 3] = -d[(j + 2) % 3] * coeff[5]
            angular[(j + 2) % 3] = d[(j + 1) % 3] * coeff[5]
            for k in cutlass.range_constexpr(3):
                angular[k] = (
                    alpha * angular[k]
                    + coeff[5]
                    * theta[j]
                    * (dalpha / alpha * (d[k] - ct * slope[k]) - slope[k])
                ) / radius
                grad[k] = (
                    angular[k] - (ratio * change[j] + dr * dot(d, dn) * axis[j]) * n[k]
                )
            _mode(
                g_workers,
                g_x,
                g_velocity,
                g_frame,
                g_drift,
                g_omega,
                g_torque,
                g_velocity_gradient,
                g_mass,
                g_volume,
                g_ids,
                g_mapped,
                g_normals,
                g_weights,
                g_pos,
                g_history,
                g_plastic,
                g_load,
                g_cells,
                g_tangent,
                g_rhs,
                g_inv,
                g_status,
                g_dt,
                g_width,
                g_n,
                g_h,
                g_young,
                g_nu,
                g_thickness,
                g_yield_ratio,
                volume_count,
                status_flag,
                normals_add,
                rhs_add,
                inv_add,
                commit,
                p,
                lane,
                6 + j,
                theta[j] - ratio * axis[j],
                1.0,
                shear,
                grad,
                force,
                diag,
            )
            _mode(
                g_workers,
                g_x,
                g_velocity,
                g_frame,
                g_drift,
                g_omega,
                g_torque,
                g_velocity_gradient,
                g_mass,
                g_volume,
                g_ids,
                g_mapped,
                g_normals,
                g_weights,
                g_pos,
                g_history,
                g_plastic,
                g_load,
                g_cells,
                g_tangent,
                g_rhs,
                g_inv,
                g_status,
                g_dt,
                g_width,
                g_n,
                g_h,
                g_young,
                g_nu,
                g_thickness,
                g_yield_ratio,
                volume_count,
                status_flag,
                normals_add,
                rhs_add,
                inv_add,
                commit,
                p,
                lane,
                9 + j,
                theta[j] - rhs[j] / inertia,
                1.0,
                inertia,
                angular,
                force,
                diag,
            )


@common_kernel
@cute.jit
def _beam(
    g_workers: Int32,
    g_x: GMemRead[F32],
    g_velocity: GMemReadWrite[F32],
    g_frame: GMemReadWrite[F32],
    g_drift: GMemReadWrite[F32],
    g_omega: GMemReadWrite[F32],
    g_torque: GMemRead[F32],
    g_velocity_gradient: GMemReadWrite[F32],
    g_mass: GMemRead[F32],
    g_volume: GMemRead[F32],
    g_ids: GMemRead[I32],
    g_mapped: GMemRead[I32],
    g_normals: GMemReadWrite[F32],
    g_weights: GMemRead[F32],
    g_pos: GMemRead[F32],
    g_history: GMemReadWrite[F32],
    g_plastic: GMemReadWrite[F32],
    g_load: GMemRead[F32],
    g_cells: GMemReadWrite[I32],
    g_tangent: GMemReadWrite[F32],
    g_rhs: GMemReadWrite[F32],
    g_inv: GMemReadWrite[F32],
    g_status: GMemReadWrite[I32],
    g_dt: Float32,
    g_width: Int32,
    g_n: Int32,
    g_h: Float32,
    g_young: Float32,
    g_nu: Float32,
    g_thickness: Float32,
    g_yield_ratio: Float32,
    volume_count: Int32,
    status_flag: GMemWrite[I32],
    normals_add: GMemWrite[F32],
    rhs_add: GMemWrite[F32],
    inv_add: GMemWrite[F32],
    commit: Constexpr[int],
    p: int | Integer,
    lane: int | Integer,
    u: LocalTensor,
    v: LocalTensor,
    line: LocalTensor,
    c: LocalTensor,
    dx: LocalTensor,
    force: LocalTensor,
    diag: LocalTensor,
):
    x, y, z, U, V, T, grad, spin, moment = local_arrays(9)
    for k in cutlass.range_constexpr(3):
        x[k] = u[k] + warp_sum(c[0] * dx[k], lane)
        y[k] = v[k] + warp_sum(c[1] * dx[k], lane)
        z[k] = line[k] + warp_sum(c[5] * dx[k], lane)
    area = _axes(x, y, U, V, T)
    if lane == 0 and (not area > 1e-08):
        status_flag.store(cutlass.Int32(4), 0)
    (rates,) = local_arrays(1)
    ea = g_young * g_volume.load(p)
    ga = ea / (2 * (1 + g_nu))
    i = 0.25 * g_thickness * g_thickness
    for j in cutlass.range_constexpr(3):
        for k in cutlass.range_constexpr(3):
            if cutlass.const_expr(j == 0):
                spin[k], moment[k] = (T[k] * c[1], T[k] * c[3])
            elif cutlass.const_expr(j == 1):
                spin[k], moment[k] = (-T[k] * c[0], -T[k] * c[2])
            else:
                spin[k] = 0.5 * (V[k] * c[0] - U[k] * c[1])
                moment[k] = 0.5 * (V[k] * c[2] - U[k] * c[3])
        angle = warp_sum(dot(spin, dx), lane)
        bend = warp_sum(dot(moment, dx), lane)
        stiffness = ea * i if cutlass.const_expr(j != 2) else 2 * ga * i
        _mode(
            g_workers,
            g_x,
            g_velocity,
            g_frame,
            g_drift,
            g_omega,
            g_torque,
            g_velocity_gradient,
            g_mass,
            g_volume,
            g_ids,
            g_mapped,
            g_normals,
            g_weights,
            g_pos,
            g_history,
            g_plastic,
            g_load,
            g_cells,
            g_tangent,
            g_rhs,
            g_inv,
            g_status,
            g_dt,
            g_width,
            g_n,
            g_h,
            g_young,
            g_nu,
            g_thickness,
            g_yield_ratio,
            volume_count,
            status_flag,
            normals_add,
            rhs_add,
            inv_add,
            commit,
            p,
            lane,
            3 + j,
            g_history.load(6 * p + 3 + j) + bend,
            1.0,
            stiffness,
            moment,
            force,
            diag,
        )
        inertia = g_mass.load(p) * i / (g_dt * g_dt)
        if cutlass.const_expr(j == 2):
            inertia *= 2.0
        target = cutlass.Float32(0.0)
        for k in cutlass.range_constexpr(3):
            axis = (U[k], V[k], T[k])[j]
            target += axis * (
                g_dt * g_omega.load(3 * p + k) + g_torque.load(3 * p + k) / inertia
            )
        _mode(
            g_workers,
            g_x,
            g_velocity,
            g_frame,
            g_drift,
            g_omega,
            g_torque,
            g_velocity_gradient,
            g_mass,
            g_volume,
            g_ids,
            g_mapped,
            g_normals,
            g_weights,
            g_pos,
            g_history,
            g_plastic,
            g_load,
            g_cells,
            g_tangent,
            g_rhs,
            g_inv,
            g_status,
            g_dt,
            g_width,
            g_n,
            g_h,
            g_young,
            g_nu,
            g_thickness,
            g_yield_ratio,
            volume_count,
            status_flag,
            normals_add,
            rhs_add,
            inv_add,
            commit,
            p,
            lane,
            9 + j,
            angle - target,
            1.0,
            inertia,
            spin,
            force,
            diag,
        )
        if cutlass.const_expr(commit):
            rates[j] = angle / g_dt
        zu, zv, zt = (dot(z, U), dot(z, V), dot(z, T))
        for k in cutlass.range_constexpr(3):
            tilt = c[0] * V[k] - c[1] * U[k]
            if cutlass.const_expr(j == 0):
                grad[k] = c[5] * U[k] + zt * c[0] * T[k] + 0.5 * zv * tilt
            elif cutlass.const_expr(j == 1):
                grad[k] = c[5] * V[k] + zt * c[1] * T[k] - 0.5 * zu * tilt
            else:
                grad[k] = (c[5] - zu * c[0] - zv * c[1]) * T[k]
        modulus = ea if cutlass.const_expr(j == 2) else 0.9 * ga
        _mode(
            g_workers,
            g_x,
            g_velocity,
            g_frame,
            g_drift,
            g_omega,
            g_torque,
            g_velocity_gradient,
            g_mass,
            g_volume,
            g_ids,
            g_mapped,
            g_normals,
            g_weights,
            g_pos,
            g_history,
            g_plastic,
            g_load,
            g_cells,
            g_tangent,
            g_rhs,
            g_inv,
            g_status,
            g_dt,
            g_width,
            g_n,
            g_h,
            g_young,
            g_nu,
            g_thickness,
            g_yield_ratio,
            volume_count,
            status_flag,
            normals_add,
            rhs_add,
            inv_add,
            commit,
            p,
            lane,
            j,
            (zu, zv, zt - 1.0)[j],
            1.0,
            modulus,
            grad,
            force,
            diag,
        )
        for k in cutlass.range_constexpr(3):
            grad[k] = (U[k] * c[0], V[k] * c[1], V[k] * c[0] + U[k] * c[1])[j]
        value = (dot(x, U) - 1.0, dot(y, V) - 1.0, dot(x, V) + dot(y, U))[j]
        _mode(
            g_workers,
            g_x,
            g_velocity,
            g_frame,
            g_drift,
            g_omega,
            g_torque,
            g_velocity_gradient,
            g_mass,
            g_volume,
            g_ids,
            g_mapped,
            g_normals,
            g_weights,
            g_pos,
            g_history,
            g_plastic,
            g_load,
            g_cells,
            g_tangent,
            g_rhs,
            g_inv,
            g_status,
            g_dt,
            g_width,
            g_n,
            g_h,
            g_young,
            g_nu,
            g_thickness,
            g_yield_ratio,
            volume_count,
            status_flag,
            normals_add,
            rhs_add,
            inv_add,
            commit,
            p,
            lane,
            6 + j,
            value,
            1.0,
            inertia,
            grad,
            force,
            diag,
        )
    if cutlass.const_expr(commit):
        lane_active = lane == 0 and g_status.load(0) == 0
        if lane_active:
            w, du, dv = local_arrays(3)
            cross(U, V, T)
            for k in cutlass.range_constexpr(3):
                g_frame.store(U[k], 9 * p + 3 * k)
                g_frame.store(V[k], 9 * p + 3 * k + 1)
                g_frame.store(z[k], 9 * p + 3 * k + 2)
                w[k] = rates[0] * U[k] + rates[1] * V[k] + rates[2] * T[k]
                g_omega.store(w[k], 3 * p + k)
            cross(w, U, du)
            cross(w, V, dv)
            axial = dot(z, T)
            if abs(axial) > 1e-08:
                for j in cutlass.range_constexpr(3):
                    rate = (
                        (z[j] - line[j]) / g_dt - dot(z, U) * du[j] - dot(z, V) * dv[j]
                    ) / axial
                    for k in cutlass.range_constexpr(3):
                        g_velocity_gradient.store(
                            du[j] * U[k] + dv[j] * V[k] + rate * T[k], 9 * p + 3 * j + k
                        )
            else:
                status_flag.store(cutlass.Int32(4), 0)


@aot_kernel("solver_mpm_shell_strain")
@variants(
    StrainSpec(0, False),
    StrainSpec(1, False),
    StrainSpec(2, False),
    StrainSpec(0, True),
    StrainSpec(1, True),
)
class StrainKernel(CuteKernel[StrainSpec]):
    @classmethod
    def default_spec(cls) -> StrainSpec:
        return StrainSpec(0, False)

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="strain",
            tensors=(
                SymbolicTensorSpec("x", "float32", (SymDim("x0"),), 4, "read"),
                SymbolicTensorSpec(
                    "velocity", "float32", (SymDim("velocity0"),), 4, "readwrite"
                ),
                SymbolicTensorSpec(
                    "frame", "float32", (SymDim("frame0"),), 4, "readwrite"
                ),
                SymbolicTensorSpec(
                    "drift", "float32", (SymDim("drift0"),), 4, "readwrite"
                ),
                SymbolicTensorSpec(
                    "omega", "float32", (SymDim("omega0"),), 4, "readwrite"
                ),
                SymbolicTensorSpec(
                    "torque", "float32", (SymDim("torque0"),), 4, "read"
                ),
                SymbolicTensorSpec(
                    "velocity_gradient",
                    "float32",
                    (SymDim("velocity_gradient0"),),
                    4,
                    "readwrite",
                ),
                SymbolicTensorSpec("mass", "float32", (SymDim("mass0"),), 4, "read"),
                SymbolicTensorSpec(
                    "volume", "float32", (SymDim("volume0"),), 4, "read"
                ),
                SymbolicTensorSpec("ids", "int32", (SymDim("ids0"),), 4, "read"),
                SymbolicTensorSpec("mapped", "int32", (SymDim("mapped0"),), 4, "read"),
                SymbolicTensorSpec(
                    "normals", "float32", (SymDim("normals0"),), 4, "readwrite"
                ),
                SymbolicTensorSpec(
                    "weights", "float32", (SymDim("weights0"),), 4, "read"
                ),
                SymbolicTensorSpec("pos", "float32", (SymDim("pos0"),), 4, "read"),
                SymbolicTensorSpec(
                    "history", "float32", (SymDim("history0"),), 4, "readwrite"
                ),
                SymbolicTensorSpec(
                    "plastic", "float32", (SymDim("plastic0"),), 4, "readwrite"
                ),
                SymbolicTensorSpec("load", "float32", (SymDim("load0"),), 4, "read"),
                SymbolicTensorSpec(
                    "cells", "int32", (SymDim("cells0"),), 4, "readwrite"
                ),
                SymbolicTensorSpec(
                    "tangent", "float32", (SymDim("tangent0"),), 4, "readwrite"
                ),
                SymbolicTensorSpec("rhs", "float32", (SymDim("rhs0"),), 4, "readwrite"),
                SymbolicTensorSpec("inv", "float32", (SymDim("inv0"),), 4, "readwrite"),
                SymbolicTensorSpec(
                    "status", "int32", (SymDim("status0"),), 4, "readwrite"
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
        x: CuteTensorLike,
        velocity: CuteTensorLike,
        frame: CuteTensorLike,
        drift: CuteTensorLike,
        omega: CuteTensorLike,
        torque: CuteTensorLike,
        velocity_gradient: CuteTensorLike,
        mass: CuteTensorLike,
        volume: CuteTensorLike,
        ids: CuteTensorLike,
        mapped: CuteTensorLike,
        normals: Addressable,
        weights: CuteTensorLike,
        pos: CuteTensorLike,
        history: CuteTensorLike,
        plastic: CuteTensorLike,
        load: CuteTensorLike,
        cells: CuteTensorLike,
        tangent: CuteTensorLike,
        rhs: Addressable,
        inv: Addressable,
        status: Addressable,
        dt: Float32,
        width: Int32,
        n: Int32,
        h: Float32,
        young: Float32,
        nu: Float32,
        thickness: Float32,
        yield_ratio: Float32,
        stream: CuteStreamLike,
    ) -> None:
        x_view: GMemRead[F32] = GMemRead(x, alignment_bytes=4)
        velocity_view: GMemReadWrite[F32] = GMemReadWrite(velocity, alignment_bytes=4)
        frame_view: GMemReadWrite[F32] = GMemReadWrite(frame, alignment_bytes=4)
        drift_view: GMemReadWrite[F32] = GMemReadWrite(drift, alignment_bytes=4)
        omega_view: GMemReadWrite[F32] = GMemReadWrite(omega, alignment_bytes=4)
        torque_view: GMemRead[F32] = GMemRead(torque, alignment_bytes=4)
        velocity_gradient_view: GMemReadWrite[F32] = GMemReadWrite(
            velocity_gradient, alignment_bytes=4
        )
        mass_view: GMemRead[F32] = GMemRead(mass, alignment_bytes=4)
        volume_view: GMemRead[F32] = GMemRead(volume, alignment_bytes=4)
        ids_view: GMemRead[I32] = GMemRead(ids, alignment_bytes=4)
        mapped_view: GMemRead[I32] = GMemRead(mapped, alignment_bytes=4)
        normals_view: GMemReadWrite[F32] = GMemReadWrite(normals, alignment_bytes=4)
        weights_view: GMemRead[F32] = GMemRead(weights, alignment_bytes=4)
        pos_view: GMemRead[F32] = GMemRead(pos, alignment_bytes=4)
        history_view: GMemReadWrite[F32] = GMemReadWrite(history, alignment_bytes=4)
        plastic_view: GMemReadWrite[F32] = GMemReadWrite(plastic, alignment_bytes=4)
        load_view: GMemRead[F32] = GMemRead(load, alignment_bytes=4)
        cells_view: GMemReadWrite[I32] = GMemReadWrite(cells, alignment_bytes=4)
        tangent_view: GMemReadWrite[F32] = GMemReadWrite(tangent, alignment_bytes=4)
        rhs_view: GMemReadWrite[F32] = GMemReadWrite(rhs, alignment_bytes=4)
        inv_view: GMemReadWrite[F32] = GMemReadWrite(inv, alignment_bytes=4)
        status_view: GMemReadWrite[I32] = GMemReadWrite(status, alignment_bytes=4)
        status_component = AtomicFlags(self.spec, status.iterator)
        normals_component = VectorAdd(self.spec, normals.iterator)
        rhs_component = VectorAdd(self.spec, rhs.iterator)
        inv_component = VectorAdd(self.spec, inv.iterator)
        self.kernel(
            workers,
            x_view,
            velocity_view,
            frame_view,
            drift_view,
            omega_view,
            torque_view,
            velocity_gradient_view,
            mass_view,
            volume_view,
            ids_view,
            mapped_view,
            normals_view,
            weights_view,
            pos_view,
            history_view,
            plastic_view,
            load_view,
            cells_view,
            tangent_view,
            rhs_view,
            inv_view,
            status_view,
            dt,
            width,
            n,
            h,
            young,
            nu,
            thickness,
            yield_ratio,
            cute.size(volume, mode=[0]),
            status_component,
            normals_component,
            rhs_component,
            inv_component,
        ).launch(grid=(workers, 1, 1), block=(128, 1, 1), stream=stream)

    @cute.kernel
    def kernel(
        self,
        g_workers: Int32,
        g_x: GMemRead[F32],
        g_velocity: GMemReadWrite[F32],
        g_frame: GMemReadWrite[F32],
        g_drift: GMemReadWrite[F32],
        g_omega: GMemReadWrite[F32],
        g_torque: GMemRead[F32],
        g_velocity_gradient: GMemReadWrite[F32],
        g_mass: GMemRead[F32],
        g_volume: GMemRead[F32],
        g_ids: GMemRead[I32],
        g_mapped: GMemRead[I32],
        g_normals: GMemReadWrite[F32],
        g_weights: GMemRead[F32],
        g_pos: GMemRead[F32],
        g_history: GMemReadWrite[F32],
        g_plastic: GMemReadWrite[F32],
        g_load: GMemRead[F32],
        g_cells: GMemReadWrite[I32],
        g_tangent: GMemReadWrite[F32],
        g_rhs: GMemReadWrite[F32],
        g_inv: GMemReadWrite[F32],
        g_status: GMemReadWrite[I32],
        g_dt: Float32,
        g_width: Int32,
        g_n: Int32,
        g_h: Float32,
        g_young: Float32,
        g_nu: Float32,
        g_thickness: Float32,
        g_yield_ratio: Float32,
        volume_count: Int32,
        status_component: AtomicFlags[StrainSpec],
        normals_component: VectorAdd,
        rhs_component: VectorAdd,
        inv_component: VectorAdd,
    ) -> None:
        status_flag: GMemWrite[I32] = GMemWrite(status_component, alignment_bytes=4)
        normals_add: GMemWrite[F32] = GMemWrite(normals_component, alignment_bytes=4)
        rhs_add: GMemWrite[F32] = GMemWrite(rhs_component, alignment_bytes=4)
        inv_add: GMemWrite[F32] = GMemWrite(inv_component, alignment_bytes=4)
        commit = cutlass.const_expr(self.spec.commit)
        rod = cutlass.const_expr(self.spec.rod)
        tid = cute.arch.block_idx()[0] * 128 + cute.arch.thread_idx()[0]
        lane = tid % 32
        for p in cutlass.range(tid // 32, volume_count, g_workers * 4):
            u, v, normal, dx, grad, force, coord, director = local_arrays(8)
            (diag,) = local_arrays(1, (3, 3))
            (coeff,) = local_arrays(1, (9,))
            for k in cutlass.range_constexpr(3):
                u[k], v[k] = (
                    g_frame.load(9 * p + 3 * k),
                    g_frame.load(9 * p + 3 * k + 1),
                )
                director[k] = g_frame.load(9 * p + 3 * k + 2)
            node, w, weight = _basis(
                g_workers,
                g_x,
                g_velocity,
                g_frame,
                g_drift,
                g_omega,
                g_torque,
                g_velocity_gradient,
                g_mass,
                g_volume,
                g_ids,
                g_mapped,
                g_normals,
                g_weights,
                g_pos,
                g_history,
                g_plastic,
                g_load,
                g_cells,
                g_tangent,
                g_rhs,
                g_inv,
                g_status,
                g_dt,
                g_width,
                g_n,
                g_h,
                g_young,
                g_nu,
                g_thickness,
                g_yield_ratio,
                volume_count,
                status_flag,
                normals_add,
                rhs_add,
                inv_add,
                p,
                lane,
                u,
                v,
                director,
                coeff,
                coord,
                rod,
            )
            (curvature,) = local_arrays(1)
            if cutlass.const_expr(commit == 2):
                if node >= 0:
                    factor = weight * g_volume.load(p)
                    for k in cutlass.range_constexpr(3):
                        normals_add.store(factor * director[k], 0 + 3 * node + k)
            else:
                if cutlass.const_expr(not rod):
                    grad.fill(0.0)
                    if node >= 0:
                        for k in cutlass.range_constexpr(3):
                            grad[k] = g_normals.load(3 * node + k)
                    length = _length(grad)
                    cu, cv = (dot(grad, u) / length, dot(grad, v) / length)
                    curvature[0] = -warp_sum(cu * coeff[0] + cv * coeff[1], lane)
                    curvature[1] = -warp_sum(cu * coeff[0] - cv * coeff[1], lane)
                    curvature[2] = -warp_sum(cu * coeff[1] + cv * coeff[0], lane)
                dx.fill(0.0)
                if node >= 0:
                    physical = g_ids.load(node)
                    if physical < 0:
                        physical = -2 - physical
                    lattice_pos(physical % (g_n * g_n * g_n), g_n, g_h, dx)
                    for k in cutlass.range_constexpr(3):
                        dx[k] = g_pos.load(3 * node + k) - dx[k]
                if cutlass.const_expr(commit):
                    for k in cutlass.range_constexpr(3):
                        speed = warp_sum(weight * dx[k], lane) / g_dt
                        if lane == 0 and g_status.load(0) == 0:
                            g_velocity.store(speed, 3 * p + k)
                for k in cutlass.range_constexpr(3):
                    dx[k] -= cute.arch.shuffle_sync(dx[k], 13)
                kv = g_young * g_volume.load(p)
                diag.fill(0.0)
                for k in cutlass.range_constexpr(3):
                    force[k] = weight * g_load.load(3 * p + k)
                if cutlass.const_expr(rod):
                    _beam(
                        g_workers,
                        g_x,
                        g_velocity,
                        g_frame,
                        g_drift,
                        g_omega,
                        g_torque,
                        g_velocity_gradient,
                        g_mass,
                        g_volume,
                        g_ids,
                        g_mapped,
                        g_normals,
                        g_weights,
                        g_pos,
                        g_history,
                        g_plastic,
                        g_load,
                        g_cells,
                        g_tangent,
                        g_rhs,
                        g_inv,
                        g_status,
                        g_dt,
                        g_width,
                        g_n,
                        g_h,
                        g_young,
                        g_nu,
                        g_thickness,
                        g_yield_ratio,
                        volume_count,
                        status_flag,
                        normals_add,
                        rhs_add,
                        inv_add,
                        commit,
                        p,
                        lane,
                        u,
                        v,
                        director,
                        coeff,
                        dx,
                        force,
                        diag,
                    )
                else:
                    for k in cutlass.range_constexpr(3):
                        u[k] += warp_sum(dx[k] * coeff[0], lane)
                        v[k] += warp_sum(dx[k] * coeff[1], lane)
                    if cutlass.const_expr(commit):
                        lane_active = lane == 0 and g_status.load(0) == 0
                        if lane_active:
                            for j in cutlass.range_constexpr(3):
                                g_frame.store(u[j], 9 * p + 3 * j)
                                g_frame.store(v[j], 9 * p + 3 * j + 1)
                    cross(u, v, normal)
                    area, lu, lv = (_length(normal), _length(u), _length(v))
                    for k in cutlass.range_constexpr(3):
                        normal[k] /= area
                        u[k] /= lu
                        v[k] /= lv
                    cosine = dot(u, v)
                    eu, ev = (cute.math.log(lu), cute.math.log(lv))
                    for mode in cutlass.range_constexpr(3):
                        curvature[mode] += warp_sum(
                            dot(normal, dx) * coeff[2 + mode], lane
                        )
                    fraction = cutlass.Float32(1)
                    if g_yield_ratio > 0.0:
                        peak = cutlass.Float32(0)
                        for face in cutlass.range_constexpr(2):
                            z = (
                                0.5 * g_thickness
                                if cutlass.const_expr(face == 0)
                                else -0.5 * g_thickness
                            )
                            (stress,) = local_arrays(1)
                            for j in cutlass.range_constexpr(3):
                                e = (eu + ev, eu - ev, cosine)[j]
                                e -= g_plastic.load(6 * p + j)
                                e += z * (curvature[j] - g_plastic.load(6 * p + 3 + j))
                                stress[j] = (
                                    0.5
                                    * e
                                    / (
                                        1.0 - g_nu
                                        if cutlass.const_expr(j == 0)
                                        else 1.0 + g_nu
                                    )
                                )
                            peak = max(
                                peak,
                                stress[0] * stress[0]
                                + 3 * (stress[1] * stress[1] + stress[2] * stress[2]),
                            )
                        if peak > g_yield_ratio * g_yield_ratio:
                            fraction = g_yield_ratio / cute.math.sqrt(peak)
                    for mode in cutlass.range_constexpr(2):
                        sign = 1.0 if cutlass.const_expr(mode == 0) else -1.0
                        for k in cutlass.range_constexpr(3):
                            grad[k] = coeff[0] * u[k] / lu + sign * coeff[1] * v[k] / lv
                        _mode(
                            g_workers,
                            g_x,
                            g_velocity,
                            g_frame,
                            g_drift,
                            g_omega,
                            g_torque,
                            g_velocity_gradient,
                            g_mass,
                            g_volume,
                            g_ids,
                            g_mapped,
                            g_normals,
                            g_weights,
                            g_pos,
                            g_history,
                            g_plastic,
                            g_load,
                            g_cells,
                            g_tangent,
                            g_rhs,
                            g_inv,
                            g_status,
                            g_dt,
                            g_width,
                            g_n,
                            g_h,
                            g_young,
                            g_nu,
                            g_thickness,
                            g_yield_ratio,
                            volume_count,
                            status_flag,
                            normals_add,
                            rhs_add,
                            inv_add,
                            commit,
                            p,
                            lane,
                            mode,
                            eu + sign * ev,
                            fraction,
                            0.5 * kv / (1 - sign * g_nu),
                            grad,
                            force,
                            diag,
                        )
                    for k in cutlass.range_constexpr(3):
                        grad[k] = (
                            coeff[0] * (v[k] - cosine * u[k]) / lu
                            + coeff[1] * (u[k] - cosine * v[k]) / lv
                        )
                    _mode(
                        g_workers,
                        g_x,
                        g_velocity,
                        g_frame,
                        g_drift,
                        g_omega,
                        g_torque,
                        g_velocity_gradient,
                        g_mass,
                        g_volume,
                        g_ids,
                        g_mapped,
                        g_normals,
                        g_weights,
                        g_pos,
                        g_history,
                        g_plastic,
                        g_load,
                        g_cells,
                        g_tangent,
                        g_rhs,
                        g_inv,
                        g_status,
                        g_dt,
                        g_width,
                        g_n,
                        g_h,
                        g_young,
                        g_nu,
                        g_thickness,
                        g_yield_ratio,
                        volume_count,
                        status_flag,
                        normals_add,
                        rhs_add,
                        inv_add,
                        commit,
                        p,
                        lane,
                        2,
                        cosine,
                        fraction,
                        0.5 * kv / (1 + g_nu),
                        grad,
                        force,
                        diag,
                    )
                    for mode in cutlass.range_constexpr(3):
                        for k in cutlass.range_constexpr(3):
                            grad[k] = coeff[2 + mode] * normal[k]
                        sign = 1.0 if cutlass.const_expr(mode == 0) else -1.0
                        bend = kv * g_thickness * g_thickness / (24 * (1 - sign * g_nu))
                        _mode(
                            g_workers,
                            g_x,
                            g_velocity,
                            g_frame,
                            g_drift,
                            g_omega,
                            g_torque,
                            g_velocity_gradient,
                            g_mass,
                            g_volume,
                            g_ids,
                            g_mapped,
                            g_normals,
                            g_weights,
                            g_pos,
                            g_history,
                            g_plastic,
                            g_load,
                            g_cells,
                            g_tangent,
                            g_rhs,
                            g_inv,
                            g_status,
                            g_dt,
                            g_width,
                            g_n,
                            g_h,
                            g_young,
                            g_nu,
                            g_thickness,
                            g_yield_ratio,
                            volume_count,
                            status_flag,
                            normals_add,
                            rhs_add,
                            inv_add,
                            commit,
                            p,
                            lane,
                            3 + mode,
                            curvature[mode],
                            fraction,
                            bend,
                            grad,
                            force,
                            diag,
                        )
                    _rotation(
                        g_workers,
                        g_x,
                        g_velocity,
                        g_frame,
                        g_drift,
                        g_omega,
                        g_torque,
                        g_velocity_gradient,
                        g_mass,
                        g_volume,
                        g_ids,
                        g_mapped,
                        g_normals,
                        g_weights,
                        g_pos,
                        g_history,
                        g_plastic,
                        g_load,
                        g_cells,
                        g_tangent,
                        g_rhs,
                        g_inv,
                        g_status,
                        g_dt,
                        g_width,
                        g_n,
                        g_h,
                        g_young,
                        g_nu,
                        g_thickness,
                        g_yield_ratio,
                        volume_count,
                        status_flag,
                        normals_add,
                        rhs_add,
                        inv_add,
                        commit,
                        p,
                        lane,
                        u,
                        v,
                        normal,
                        director,
                        area,
                        lu,
                        lv,
                        cosine,
                        coeff,
                        dx,
                        force,
                        diag,
                    )
                for k in cutlass.range_constexpr(3):
                    difference = g_drift.load(3 * p + k) + warp_sum(
                        (w - weight) * dx[k], lane
                    )
                    if cutlass.const_expr(commit):
                        if lane == 0 and g_status.load(0) == 0:
                            g_drift.store(difference, 3 * p + k)
                    else:
                        grad.fill(0.0)
                        grad[k] = w - weight
                        _mode(
                            g_workers,
                            g_x,
                            g_velocity,
                            g_frame,
                            g_drift,
                            g_omega,
                            g_torque,
                            g_velocity_gradient,
                            g_mass,
                            g_volume,
                            g_ids,
                            g_mapped,
                            g_normals,
                            g_weights,
                            g_pos,
                            g_history,
                            g_plastic,
                            g_load,
                            g_cells,
                            g_tangent,
                            g_rhs,
                            g_inv,
                            g_status,
                            g_dt,
                            g_width,
                            g_n,
                            g_h,
                            g_young,
                            g_nu,
                            g_thickness,
                            g_yield_ratio,
                            volume_count,
                            status_flag,
                            normals_add,
                            rhs_add,
                            inv_add,
                            commit,
                            p,
                            lane,
                            12 + k,
                            difference,
                            1.0,
                            kv / (2 * (1 + g_nu) * g_h * g_h),
                            grad,
                            force,
                            diag,
                        )
                if cutlass.const_expr(not commit):
                    g_cells.store(node, 32 * p + lane)
                    aux = 32 * ((3 * SHELL_ROWS + 5) * p + 3 * SHELL_ROWS) + 5 * lane
                    scale = (
                        kv
                        * g_thickness
                        * g_thickness
                        / ((1 - g_nu * g_nu) * g_h * g_h * g_h * g_h)
                    )
                    g_tangent.store(weight, aux)
                    g_tangent.store(scale, aux + 1)
                    lump = (
                        weight * scale * max(0.0, 1 - weight * (1 + dot(coord, coord)))
                    )
                    for k in cutlass.range_constexpr(3):
                        g_tangent.store(coord[k], aux + 2 + k)
                        force[k] -= (
                            weight * scale * fluctuation(dx[k], lane, weight, coord)
                        )
                        diag[k, k] += lump
                    if node >= 0:
                        for k in cutlass.range_constexpr(3):
                            rhs_add.store(force[k], 0 + 3 * node + k)
                            for j in cutlass.range_constexpr(3):
                                inv_add.store(
                                    diag[k, j], 0 + g_width * (3 * node + k) + 3 + j
                                )
