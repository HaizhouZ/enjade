"""Fluid wall projection, normals and viscous velocity stages."""

from cutlass.base_dsl.typing import Constexpr
from cutlass.cute import Boolean, Float, Float32, Int32, Integer, TensorSSA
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

from enjade.backend.device.spec import Addressable
from enjade.backend.math.common import dot
from enjade.core.operators._stflip_math.common import cross, hit, norm, sat, unit, vec
from enjade.domains.fluid.transport_wall.components import ImpulseAdd
from enjade.domains.fluid.transport_wall.spec import WallSpec


@common_kernel
@cute.jit
def inside(nx: Int32, ny: Int32, nz: Int32, i: int | Integer) -> bool | Boolean:
    x, y, z = i % nx, i // nx % ny, i // (nx * ny)
    return x > 0 and x < nx - 1 and y > 0 and y < ny - 1 and z > 0 and z < nz - 1


@common_kernel
@cute.jit
def index3(
    nx: Int32, ny: Int32, x: int | Integer, y: int | Integer, z: int | Integer
) -> int | Integer:
    return x + nx * (y + ny * z)


@common_kernel
@cute.jit
def center3(nx: Int32, ny: Int32, h: Float32, i: int | Integer) -> TensorSSA:
    return (
        vec(
            cutlass.Float32(i % nx) - 0.5,
            cutlass.Float32(i // nx % ny) - 0.5,
            cutlass.Float32(i // (nx * ny)) - 0.5,
        )
        * h
    )


@common_kernel
@cute.jit
def read_f3(x: GMemRead[F32], i: int | Integer) -> TensorSSA:
    return vec(x.load(3 * i), x.load(3 * i + 1), x.load(3 * i + 2))


@common_kernel
@cute.jit
def read_rw3(x: GMemReadWrite[F32], i: int | Integer) -> TensorSSA:
    return vec(x.load(3 * i), x.load(3 * i + 1), x.load(3 * i + 2))


@common_kernel
@cute.jit
def read_i3(x: GMemRead[I32], i: int | Integer) -> TensorSSA:
    return vec(x.load(3 * i), x.load(3 * i + 1), x.load(3 * i + 2), cutlass.Int32)


@common_kernel
@cute.jit
def write_rw3(data: GMemReadWrite[F32], i: int | Integer, x: TensorSSA) -> None:
    for k in cutlass.range_constexpr(3):
        data.store(x[k], 3 * i + k)


@common_kernel
@cute.jit
def interp3(x: GMemRead[F32], t: TensorSSA, b: TensorSSA) -> TensorSSA:
    return read_f3(x, t[0]) * b[0] + read_f3(x, t[1]) * b[1] + read_f3(x, t[2]) * b[2]


@common_kernel
@cute.jit
def wall_speed(
    prev: GMemRead[F32], now: GMemRead[F32], dt: Float32, t: TensorSSA, b: TensorSSA
) -> TensorSSA:
    return (interp3(now, t, b) - interp3(prev, t, b)) * (1.0 / dt)


@common_kernel
@cute.jit
def react(out: GMemWrite[F32], t: TensorSSA, b: TensorSSA, impulse: TensorSSA) -> None:
    for k in cutlass.range_constexpr(3):
        for j in cutlass.range_constexpr(3):
            out.store(impulse[j] * b[k], 3 * t[k] + j)


@common_kernel
@cute.jit
def _gas_sample(
    g_nx: Int32,
    g_ny: Int32,
    g_nz: Int32,
    g_nt: Int32,
    g_dt: Float32,
    g_h: Float32,
    g_eta: Float32,
    g_gx: Float32,
    g_gy: Float32,
    g_gz: Float32,
    g_air_density: Float32,
    g_warm_start: Int32,
    g_nu: Float32,
    g_k: Int32,
    g_slip: Float32,
    g_theta: Float32,
    g_hysteresis: Float32,
    g_wet_speed: Float32,
    g_faces: GMemReadWrite[F32],
    g_face_ids: GMemReadWrite[I32],
    g_cells: GMemRead[F32],
    g_air: GMemReadWrite[F32],
    g_normal: GMemReadWrite[F32],
    g_tmp: GMemReadWrite[F32],
    g_warm: GMemReadWrite[F32],
    g_prev: GMemRead[F32],
    g_now: GMemRead[F32],
    g_tri: GMemRead[I32],
    g_head: GMemRead[I32],
    g_links: GMemRead[I32],
    g_color: GMemRead[F32],
    impulse_add: GMemWrite[F32],
    pos: TensorSSA,
    axis: int | Integer,
) -> float | Float:
    p = pos * (1.0 / g_h) + 0.5 + unit(axis) * 0.5
    l = cutlass.Int32(cute.math.floor(p[0]))
    m = cutlass.Int32(cute.math.floor(p[1]))
    n = cutlass.Int32(cute.math.floor(p[2]))
    u = cutlass.Float32(0)
    for k in cutlass.range(8):
        x, y, z = (l + (k & 1), m + (k >> 1 & 1), n + (k >> 2))
        w = (1.0 - abs(p[0] - x)) * (1.0 - abs(p[1] - y)) * (1.0 - abs(p[2] - z))
        j = index3(
            g_nx,
            g_ny,
            max(1, min(x, g_nx - 2 + cutlass.Int32(axis == 0))),
            max(1, min(y, g_ny - 2 + cutlass.Int32(axis == 1))),
            max(1, min(z, g_nz - 2 + cutlass.Int32(axis == 2))),
        )
        u += w * g_air.load(3 * j + axis)
    return u


@common_kernel
@cute.jit
def _gas_velocity(
    g_nx: Int32,
    g_ny: Int32,
    g_nz: Int32,
    g_nt: Int32,
    g_dt: Float32,
    g_h: Float32,
    g_eta: Float32,
    g_gx: Float32,
    g_gy: Float32,
    g_gz: Float32,
    g_air_density: Float32,
    g_warm_start: Int32,
    g_nu: Float32,
    g_k: Int32,
    g_slip: Float32,
    g_theta: Float32,
    g_hysteresis: Float32,
    g_wet_speed: Float32,
    g_faces: GMemReadWrite[F32],
    g_face_ids: GMemReadWrite[I32],
    g_cells: GMemRead[F32],
    g_air: GMemReadWrite[F32],
    g_normal: GMemReadWrite[F32],
    g_tmp: GMemReadWrite[F32],
    g_warm: GMemReadWrite[F32],
    g_prev: GMemRead[F32],
    g_now: GMemRead[F32],
    g_tri: GMemRead[I32],
    g_head: GMemRead[I32],
    g_links: GMemRead[I32],
    g_color: GMemRead[F32],
    impulse_add: GMemWrite[F32],
    p: TensorSSA,
) -> TensorSSA:
    return vec(
        _gas_sample(
            g_nx,
            g_ny,
            g_nz,
            g_nt,
            g_dt,
            g_h,
            g_eta,
            g_gx,
            g_gy,
            g_gz,
            g_air_density,
            g_warm_start,
            g_nu,
            g_k,
            g_slip,
            g_theta,
            g_hysteresis,
            g_wet_speed,
            g_faces,
            g_face_ids,
            g_cells,
            g_air,
            g_normal,
            g_tmp,
            g_warm,
            g_prev,
            g_now,
            g_tri,
            g_head,
            g_links,
            g_color,
            impulse_add,
            p,
            0,
        ),
        _gas_sample(
            g_nx,
            g_ny,
            g_nz,
            g_nt,
            g_dt,
            g_h,
            g_eta,
            g_gx,
            g_gy,
            g_gz,
            g_air_density,
            g_warm_start,
            g_nu,
            g_k,
            g_slip,
            g_theta,
            g_hysteresis,
            g_wet_speed,
            g_faces,
            g_face_ids,
            g_cells,
            g_air,
            g_normal,
            g_tmp,
            g_warm,
            g_prev,
            g_now,
            g_tri,
            g_head,
            g_links,
            g_color,
            impulse_add,
            p,
            1,
        ),
        _gas_sample(
            g_nx,
            g_ny,
            g_nz,
            g_nt,
            g_dt,
            g_h,
            g_eta,
            g_gx,
            g_gy,
            g_gz,
            g_air_density,
            g_warm_start,
            g_nu,
            g_k,
            g_slip,
            g_theta,
            g_hysteresis,
            g_wet_speed,
            g_faces,
            g_face_ids,
            g_cells,
            g_air,
            g_normal,
            g_tmp,
            g_warm,
            g_prev,
            g_now,
            g_tri,
            g_head,
            g_links,
            g_color,
            impulse_add,
            p,
            2,
        ),
    )


@common_kernel
@cute.jit
def _face_normal(
    g_nx: Int32,
    g_ny: Int32,
    g_nz: Int32,
    g_nt: Int32,
    g_dt: Float32,
    g_h: Float32,
    g_eta: Float32,
    g_gx: Float32,
    g_gy: Float32,
    g_gz: Float32,
    g_air_density: Float32,
    g_warm_start: Int32,
    g_nu: Float32,
    g_k: Int32,
    g_slip: Float32,
    g_theta: Float32,
    g_hysteresis: Float32,
    g_wet_speed: Float32,
    g_faces: GMemReadWrite[F32],
    g_face_ids: GMemReadWrite[I32],
    g_cells: GMemRead[F32],
    g_air: GMemReadWrite[F32],
    g_normal: GMemReadWrite[F32],
    g_tmp: GMemReadWrite[F32],
    g_warm: GMemReadWrite[F32],
    g_prev: GMemRead[F32],
    g_now: GMemRead[F32],
    g_tri: GMemRead[I32],
    g_head: GMemRead[I32],
    g_links: GMemRead[I32],
    g_color: GMemRead[F32],
    impulse_add: GMemWrite[F32],
    t: CuteTensorLike | TensorSSA,
) -> TensorSSA:
    a = read_f3(g_prev, t[0])
    return cross(read_f3(g_prev, t[1]) - a, read_f3(g_prev, t[2]) - a)


@common_kernel
@cute.jit
def _viscous(
    g_nx: Int32,
    g_ny: Int32,
    g_nz: Int32,
    g_nt: Int32,
    g_dt: Float32,
    g_h: Float32,
    g_eta: Float32,
    g_gx: Float32,
    g_gy: Float32,
    g_gz: Float32,
    g_air_density: Float32,
    g_warm_start: Int32,
    g_nu: Float32,
    g_k: Int32,
    g_slip: Float32,
    g_theta: Float32,
    g_hysteresis: Float32,
    g_wet_speed: Float32,
    g_faces: GMemReadWrite[F32],
    g_face_ids: GMemReadWrite[I32],
    g_cells: GMemRead[F32],
    g_air: GMemReadWrite[F32],
    g_normal: GMemReadWrite[F32],
    g_tmp: GMemReadWrite[F32],
    g_warm: GMemReadWrite[F32],
    g_prev: GMemRead[F32],
    g_now: GMemRead[F32],
    g_tri: GMemRead[I32],
    g_head: GMemRead[I32],
    g_links: GMemRead[I32],
    g_color: GMemRead[F32],
    impulse_add: GMemWrite[F32],
    f: int | Integer,
) -> bool | Boolean:
    return g_faces.load(f + 4) > 0 and g_faces.load(f) > 1e-09


@common_kernel
@cute.jit
def _neighbor(
    g_nx: Int32,
    g_ny: Int32,
    g_nz: Int32,
    g_nt: Int32,
    g_dt: Float32,
    g_h: Float32,
    g_eta: Float32,
    g_gx: Float32,
    g_gy: Float32,
    g_gz: Float32,
    g_air_density: Float32,
    g_warm_start: Int32,
    g_nu: Float32,
    g_k: Int32,
    g_slip: Float32,
    g_theta: Float32,
    g_hysteresis: Float32,
    g_wet_speed: Float32,
    g_faces: GMemReadWrite[F32],
    g_face_ids: GMemReadWrite[I32],
    g_cells: GMemRead[F32],
    g_air: GMemReadWrite[F32],
    g_normal: GMemReadWrite[F32],
    g_tmp: GMemReadWrite[F32],
    g_warm: GMemReadWrite[F32],
    g_prev: GMemRead[F32],
    g_now: GMemRead[F32],
    g_tri: GMemRead[I32],
    g_head: GMemRead[I32],
    g_links: GMemRead[I32],
    g_color: GMemRead[F32],
    impulse_add: GMemWrite[F32],
    i: int | Integer,
    axis: Constexpr[int],
    sign: Constexpr[int],
) -> int | Integer:
    j = i + sign * (1, g_nx, g_nx * g_ny)[axis]
    edge = j if cutlass.const_expr(sign > 0) else i
    return j if g_faces.load(27 * edge + 9 * axis + 4) > 0 else i


@common_kernel
@cute.jit
def normalize(
    g_nx: Int32,
    g_ny: Int32,
    g_nz: Int32,
    g_nt: Int32,
    g_dt: Float32,
    g_h: Float32,
    g_eta: Float32,
    g_gx: Float32,
    g_gy: Float32,
    g_gz: Float32,
    g_air_density: Float32,
    g_warm_start: Int32,
    g_nu: Float32,
    g_k: Int32,
    g_slip: Float32,
    g_theta: Float32,
    g_hysteresis: Float32,
    g_wet_speed: Float32,
    g_faces: GMemReadWrite[F32],
    g_face_ids: GMemReadWrite[I32],
    g_cells: GMemRead[F32],
    g_air: GMemReadWrite[F32],
    g_normal: GMemReadWrite[F32],
    g_tmp: GMemReadWrite[F32],
    g_warm: GMemReadWrite[F32],
    g_prev: GMemRead[F32],
    g_now: GMemRead[F32],
    g_tri: GMemRead[I32],
    g_head: GMemRead[I32],
    g_links: GMemRead[I32],
    g_color: GMemRead[F32],
    impulse_add: GMemWrite[F32],
    i: int | Integer,
) -> None:
    gravity = vec(g_gx, g_gy, g_gz)
    for a in cutlass.range(3):
        f = 27 * i + 9 * a
        d = 1 if a == 0 else g_nx if a == 1 else g_nx * g_ny
        j = i - d
        mass = g_faces.load(f)
        old = g_faces.load(f + 1) / mass if mass > 1e-09 else 0.0
        g_faces.store(old, f + 2)
        g_face_ids.store(-1, f + 5)
        if (
            not inside(g_nx, g_ny, g_nz, i)
            or j < 0
            or (not inside(g_nx, g_ny, g_nz, j))
        ):
            g_faces.store(0.0, f + 3)
        else:
            water = sat(mass / g_eta)
            if g_air_density > 0:
                rho = water + (1.0 - water) * g_air_density
                if water < 1:
                    p = center3(g_nx, g_ny, g_h, i) - unit(a) * (0.5 * g_h)
                    mid = p - _gas_velocity(
                        g_nx,
                        g_ny,
                        g_nz,
                        g_nt,
                        g_dt,
                        g_h,
                        g_eta,
                        g_gx,
                        g_gy,
                        g_gz,
                        g_air_density,
                        g_warm_start,
                        g_nu,
                        g_k,
                        g_slip,
                        g_theta,
                        g_hysteresis,
                        g_wet_speed,
                        g_faces,
                        g_face_ids,
                        g_cells,
                        g_air,
                        g_normal,
                        g_tmp,
                        g_warm,
                        g_prev,
                        g_now,
                        g_tri,
                        g_head,
                        g_links,
                        g_color,
                        impulse_add,
                        p,
                    ) * (0.5 * g_dt)
                    gas = _gas_sample(
                        g_nx,
                        g_ny,
                        g_nz,
                        g_nt,
                        g_dt,
                        g_h,
                        g_eta,
                        g_gx,
                        g_gy,
                        g_gz,
                        g_air_density,
                        g_warm_start,
                        g_nu,
                        g_k,
                        g_slip,
                        g_theta,
                        g_hysteresis,
                        g_wet_speed,
                        g_faces,
                        g_face_ids,
                        g_cells,
                        g_air,
                        g_normal,
                        g_tmp,
                        g_warm,
                        g_prev,
                        g_now,
                        g_tri,
                        g_head,
                        g_links,
                        g_color,
                        impulse_add,
                        p
                        - _gas_velocity(
                            g_nx,
                            g_ny,
                            g_nz,
                            g_nt,
                            g_dt,
                            g_h,
                            g_eta,
                            g_gx,
                            g_gy,
                            g_gz,
                            g_air_density,
                            g_warm_start,
                            g_nu,
                            g_k,
                            g_slip,
                            g_theta,
                            g_hysteresis,
                            g_wet_speed,
                            g_faces,
                            g_face_ids,
                            g_cells,
                            g_air,
                            g_normal,
                            g_tmp,
                            g_warm,
                            g_prev,
                            g_now,
                            g_tri,
                            g_head,
                            g_links,
                            g_color,
                            impulse_add,
                            mid,
                        )
                        * g_dt,
                        a,
                    )
                    old = (water * old + (1.0 - water) * g_air_density * gas) / rho
                    g_faces.store(old, f + 2)
                g_faces.store(1.0 / rho, f + 4)
            else:
                g_faces.store(1.0 / max(0.05, water), f + 4)
            g_faces.store(old + g_dt * gravity[a], f + 3)
            if g_nt != 0 and (
                g_air_density != 0
                or g_cells.load(6 * i) != 0
                or g_cells.load(6 * j) != 0
                or (mass != 0)
            ):
                x, y = (center3(g_nx, g_ny, g_h, i), center3(g_nx, g_ny, g_h, j))
                nearest = cutlass.Float32(2)
                link = g_head.load(i)
                while link >= 0:
                    tri = g_links.load(2 * link)
                    t = read_i3(g_tri, tri)
                    valid, u, bary = hit(
                        x,
                        y,
                        read_f3(g_prev, t[0]),
                        read_f3(g_prev, t[1]),
                        read_f3(g_prev, t[2]),
                    )
                    if valid and abs(u - 0.5) < nearest:
                        nearest = abs(u - 0.5)
                        g_face_ids.store(tri, f + 5)
                        write_rw3(g_faces, 9 * i + 3 * a + 2, bary)
                        g_faces.store(0.0, f + 4)
                        g_faces.store(
                            wall_speed(g_prev, g_now, g_dt, t, bary)[a], f + 3
                        )
                    link = g_links.load(2 * link + 1)


@common_kernel
@cute.jit
def project(
    g_nx: Int32,
    g_ny: Int32,
    g_nz: Int32,
    g_nt: Int32,
    g_dt: Float32,
    g_h: Float32,
    g_eta: Float32,
    g_gx: Float32,
    g_gy: Float32,
    g_gz: Float32,
    g_air_density: Float32,
    g_warm_start: Int32,
    g_nu: Float32,
    g_k: Int32,
    g_slip: Float32,
    g_theta: Float32,
    g_hysteresis: Float32,
    g_wet_speed: Float32,
    g_faces: GMemReadWrite[F32],
    g_face_ids: GMemReadWrite[I32],
    g_cells: GMemRead[F32],
    g_air: GMemReadWrite[F32],
    g_normal: GMemReadWrite[F32],
    g_tmp: GMemReadWrite[F32],
    g_warm: GMemReadWrite[F32],
    g_prev: GMemRead[F32],
    g_now: GMemRead[F32],
    g_tri: GMemRead[I32],
    g_head: GMemRead[I32],
    g_links: GMemRead[I32],
    g_color: GMemRead[F32],
    impulse_add: GMemWrite[F32],
    i: int | Integer,
) -> None:
    upper = g_cells.load(6 * i + 1) if g_cells.load(6 * i + 5) != 0 else 0.0
    if g_warm_start != 0:
        g_warm.store(upper, i)
    for a in cutlass.range_constexpr(3):
        j = i - (1, g_nx, g_nx * g_ny)[a]
        if j >= 0:
            f = 27 * i + 9 * a
            dp = (
                g_cells.load(6 * j + 1) if g_cells.load(6 * j + 5) != 0 else 0.0
            ) - upper
            g_faces.store(g_faces.load(f + 3) + g_faces.load(f + 4) * dp, f + 3)
            if g_air_density != 0:
                g_air.store(g_faces.load(f + 3), 3 * i + a)
            bary = read_rw3(g_faces, 9 * i + 3 * a + 2)
            if g_face_ids.load(f + 5) >= 0 and g_nt != 0 and (dot(bary, bary) > 0):
                t = read_i3(g_tri, g_face_ids.load(f + 5))
                if dp != 0:
                    react(
                        impulse_add, t, bary, unit(a) * (1000.0 * g_h * g_h * g_h * dp)
                    )
                normal = _face_normal(
                    g_nx,
                    g_ny,
                    g_nz,
                    g_nt,
                    g_dt,
                    g_h,
                    g_eta,
                    g_gx,
                    g_gy,
                    g_gz,
                    g_air_density,
                    g_warm_start,
                    g_nu,
                    g_k,
                    g_slip,
                    g_theta,
                    g_hysteresis,
                    g_wet_speed,
                    g_faces,
                    g_face_ids,
                    g_cells,
                    g_air,
                    g_normal,
                    g_tmp,
                    g_warm,
                    g_prev,
                    g_now,
                    g_tri,
                    g_head,
                    g_links,
                    g_color,
                    impulse_add,
                    t,
                )
                fraction = normal[a] * normal[a] / max(dot(normal, normal), 1e-24)
                if fraction < 0.995:
                    g_faces.store(
                        g_faces.load(f + 2) + g_dt * (g_gx, g_gy, g_gz)[a], f + 3
                    )


@common_kernel
@cute.jit
def diffuse(
    g_nx: Int32,
    g_ny: Int32,
    g_nz: Int32,
    g_nt: Int32,
    g_dt: Float32,
    g_h: Float32,
    g_eta: Float32,
    g_gx: Float32,
    g_gy: Float32,
    g_gz: Float32,
    g_air_density: Float32,
    g_warm_start: Int32,
    g_nu: Float32,
    g_k: Int32,
    g_slip: Float32,
    g_theta: Float32,
    g_hysteresis: Float32,
    g_wet_speed: Float32,
    g_faces: GMemReadWrite[F32],
    g_face_ids: GMemReadWrite[I32],
    g_cells: GMemRead[F32],
    g_air: GMemReadWrite[F32],
    g_normal: GMemReadWrite[F32],
    g_tmp: GMemReadWrite[F32],
    g_warm: GMemReadWrite[F32],
    g_prev: GMemRead[F32],
    g_now: GMemRead[F32],
    g_tri: GMemRead[I32],
    g_head: GMemRead[I32],
    g_links: GMemRead[I32],
    g_color: GMemRead[F32],
    impulse_add: GMemWrite[F32],
    i: int | Integer,
) -> None:
    if inside(g_nx, g_ny, g_nz, i):
        r = g_nu * g_dt / (g_h * g_h)
        for a in cutlass.range_constexpr(3):
            f = 27 * i + 9 * a
            if _viscous(
                g_nx,
                g_ny,
                g_nz,
                g_nt,
                g_dt,
                g_h,
                g_eta,
                g_gx,
                g_gy,
                g_gz,
                g_air_density,
                g_warm_start,
                g_nu,
                g_k,
                g_slip,
                g_theta,
                g_hysteresis,
                g_wet_speed,
                g_faces,
                g_face_ids,
                g_cells,
                g_air,
                g_normal,
                g_tmp,
                g_warm,
                g_prev,
                g_now,
                g_tri,
                g_head,
                g_links,
                g_color,
                impulse_add,
                f,
            ):
                n, u = (cutlass.Float32(0), g_faces.load(f + 3))
                for b in cutlass.range(3):
                    stride = 1 if b == 0 else g_nx if b == 1 else g_nx * g_ny
                    for sign in cutlass.range_constexpr(-1, 2, 2):
                        j = i + sign * stride
                        edge = j if cutlass.const_expr(sign > 0) else i
                        lo = 27 * edge + 9 * b
                        hi = lo - 27 * (1, g_nx, g_nx * g_ny)[a]
                        if b != a and (
                            g_faces.load(lo + 4) == 0 or g_faces.load(hi + 4) == 0
                        ):
                            if g_slip >= 0:
                                wall = lo if g_faces.load(lo + 4) == 0 else hi
                                coeff = g_h / (g_slip + 0.5 * g_h)
                                speed = cutlass.Float32(0)
                                bary = read_rw3(g_faces, wall // 3 + 2)
                                if (
                                    g_nt != 0
                                    and g_face_ids.load(wall + 5) >= 0
                                    and (dot(bary, bary) > 0)
                                ):
                                    speed = wall_speed(
                                        g_prev,
                                        g_now,
                                        g_dt,
                                        read_i3(g_tri, g_face_ids.load(wall + 5)),
                                        bary,
                                    )[a]
                                u += r * coeff * speed
                                n += coeff
                        elif _viscous(
                            g_nx,
                            g_ny,
                            g_nz,
                            g_nt,
                            g_dt,
                            g_h,
                            g_eta,
                            g_gx,
                            g_gy,
                            g_gz,
                            g_air_density,
                            g_warm_start,
                            g_nu,
                            g_k,
                            g_slip,
                            g_theta,
                            g_hysteresis,
                            g_wet_speed,
                            g_faces,
                            g_face_ids,
                            g_cells,
                            g_air,
                            g_normal,
                            g_tmp,
                            g_warm,
                            g_prev,
                            g_now,
                            g_tri,
                            g_head,
                            g_links,
                            g_color,
                            impulse_add,
                            27 * j + 9 * a,
                        ):
                            vel = g_faces.load(27 * j + 9 * a + 3)
                            if g_k != 0:
                                vel = (
                                    g_tmp.load(3 * j + a)
                                    if g_k % 2 != 0
                                    else g_normal.load(3 * j + a)
                                )
                            u += r * vel
                            n += 1.0
                if g_k % 2 != 0:
                    g_normal.store(u / (1.0 + n * r), 3 * i + a)
                else:
                    g_tmp.store(u / (1.0 + n * r), 3 * i + a)


@common_kernel
@cute.jit
def apply_velocity(
    g_nx: Int32,
    g_ny: Int32,
    g_nz: Int32,
    g_nt: Int32,
    g_dt: Float32,
    g_h: Float32,
    g_eta: Float32,
    g_gx: Float32,
    g_gy: Float32,
    g_gz: Float32,
    g_air_density: Float32,
    g_warm_start: Int32,
    g_nu: Float32,
    g_k: Int32,
    g_slip: Float32,
    g_theta: Float32,
    g_hysteresis: Float32,
    g_wet_speed: Float32,
    g_faces: GMemReadWrite[F32],
    g_face_ids: GMemReadWrite[I32],
    g_cells: GMemRead[F32],
    g_air: GMemReadWrite[F32],
    g_normal: GMemReadWrite[F32],
    g_tmp: GMemReadWrite[F32],
    g_warm: GMemReadWrite[F32],
    g_prev: GMemRead[F32],
    g_now: GMemRead[F32],
    g_tri: GMemRead[I32],
    g_head: GMemRead[I32],
    g_links: GMemRead[I32],
    g_color: GMemRead[F32],
    impulse_add: GMemWrite[F32],
    i: int | Integer,
) -> None:
    for a in cutlass.range_constexpr(3):
        f = 27 * i + 9 * a
        if _viscous(
            g_nx,
            g_ny,
            g_nz,
            g_nt,
            g_dt,
            g_h,
            g_eta,
            g_gx,
            g_gy,
            g_gz,
            g_air_density,
            g_warm_start,
            g_nu,
            g_k,
            g_slip,
            g_theta,
            g_hysteresis,
            g_wet_speed,
            g_faces,
            g_face_ids,
            g_cells,
            g_air,
            g_normal,
            g_tmp,
            g_warm,
            g_prev,
            g_now,
            g_tri,
            g_head,
            g_links,
            g_color,
            impulse_add,
            f,
        ):
            u = g_tmp.load(3 * i + a) if g_k % 2 != 0 else g_normal.load(3 * i + a)
            g_faces.store(u, f + 3)
            if g_slip >= 0 and g_nt != 0:
                for b in cutlass.range(3):
                    if b != a:
                        stride = 1 if b == 0 else g_nx if b == 1 else g_nx * g_ny
                        for sign in cutlass.range(2):
                            lo = 27 * (i + sign * stride) + 9 * b
                            hi = lo - 27 * (1, g_nx, g_nx * g_ny)[a]
                            wall = lo if g_faces.load(lo + 4) == 0 else hi
                            bary = read_rw3(g_faces, wall // 3 + 2)
                            if (
                                g_faces.load(wall + 4) == 0
                                and g_face_ids.load(wall + 5) >= 0
                                and (dot(bary, bary) != 0)
                            ):
                                t = read_i3(g_tri, g_face_ids.load(wall + 5))
                                speed = wall_speed(g_prev, g_now, g_dt, t, bary)[a]
                                scale = (
                                    1000.0
                                    * g_h
                                    * g_h
                                    * g_nu
                                    * g_dt
                                    / (g_slip + 0.5 * g_h)
                                )
                                react(
                                    impulse_add,
                                    t,
                                    bary,
                                    unit(a) * (scale * (u - speed)),
                                )


@common_kernel
@cute.jit
def normals(
    g_nx: Int32,
    g_ny: Int32,
    g_nz: Int32,
    g_nt: Int32,
    g_dt: Float32,
    g_h: Float32,
    g_eta: Float32,
    g_gx: Float32,
    g_gy: Float32,
    g_gz: Float32,
    g_air_density: Float32,
    g_warm_start: Int32,
    g_nu: Float32,
    g_k: Int32,
    g_slip: Float32,
    g_theta: Float32,
    g_hysteresis: Float32,
    g_wet_speed: Float32,
    g_faces: GMemReadWrite[F32],
    g_face_ids: GMemReadWrite[I32],
    g_cells: GMemRead[F32],
    g_air: GMemReadWrite[F32],
    g_normal: GMemReadWrite[F32],
    g_tmp: GMemReadWrite[F32],
    g_warm: GMemReadWrite[F32],
    g_prev: GMemRead[F32],
    g_now: GMemRead[F32],
    g_tri: GMemRead[I32],
    g_head: GMemRead[I32],
    g_links: GMemRead[I32],
    g_color: GMemRead[F32],
    impulse_add: GMemWrite[F32],
    i: int | Integer,
) -> None:
    if inside(g_nx, g_ny, g_nz, i):
        wall, vw = (vec(0, 0, 0), vec(0, 0, 0))
        gradient = cute.make_rmem_tensor(cute.make_layout((3,)), cutlass.Float32)
        velocity = cute.make_rmem_tensor(cute.make_layout((3,)), cutlass.Float32)
        walls = cutlass.Int32(0)
        for b in cutlass.range_constexpr(3):
            hi, lo = (
                _neighbor(
                    g_nx,
                    g_ny,
                    g_nz,
                    g_nt,
                    g_dt,
                    g_h,
                    g_eta,
                    g_gx,
                    g_gy,
                    g_gz,
                    g_air_density,
                    g_warm_start,
                    g_nu,
                    g_k,
                    g_slip,
                    g_theta,
                    g_hysteresis,
                    g_wet_speed,
                    g_faces,
                    g_face_ids,
                    g_cells,
                    g_air,
                    g_normal,
                    g_tmp,
                    g_warm,
                    g_prev,
                    g_now,
                    g_tri,
                    g_head,
                    g_links,
                    g_color,
                    impulse_add,
                    i,
                    b,
                    1,
                ),
                _neighbor(
                    g_nx,
                    g_ny,
                    g_nz,
                    g_nt,
                    g_dt,
                    g_h,
                    g_eta,
                    g_gx,
                    g_gy,
                    g_gz,
                    g_air_density,
                    g_warm_start,
                    g_nu,
                    g_k,
                    g_slip,
                    g_theta,
                    g_hysteresis,
                    g_wet_speed,
                    g_faces,
                    g_face_ids,
                    g_cells,
                    g_air,
                    g_normal,
                    g_tmp,
                    g_warm,
                    g_prev,
                    g_now,
                    g_tri,
                    g_head,
                    g_links,
                    g_color,
                    impulse_add,
                    i,
                    b,
                    -1,
                ),
            )
            gradient[b] = (g_color.load(lo) - g_color.load(hi)) / (
                1.0 + cutlass.Float32(hi != i and lo != i)
            )
            d = (1, g_nx, g_nx * g_ny)[b]
            f = 27 * i + 9 * b
            velocity[b] = 0.5 * (g_faces.load(f + 3) + g_faces.load(f + 27 * d + 3))
            for sign in cutlass.range_constexpr(-1, 2, 2):
                edge = f + 27 * d if cutlass.const_expr(sign > 0) else f
                if g_faces.load(edge + 4) <= 0:
                    inward = unit(b) * -sign
                    bary = read_rw3(g_faces, edge // 3 + 2)
                    if (
                        g_face_ids.load(edge + 5) >= 0
                        and g_nt != 0
                        and (dot(bary, bary) > 0)
                    ):
                        t = read_i3(g_tri, g_face_ids.load(edge + 5))
                        m = _face_normal(
                            g_nx,
                            g_ny,
                            g_nz,
                            g_nt,
                            g_dt,
                            g_h,
                            g_eta,
                            g_gx,
                            g_gy,
                            g_gz,
                            g_air_density,
                            g_warm_start,
                            g_nu,
                            g_k,
                            g_slip,
                            g_theta,
                            g_hysteresis,
                            g_wet_speed,
                            g_faces,
                            g_face_ids,
                            g_cells,
                            g_air,
                            g_normal,
                            g_tmp,
                            g_warm,
                            g_prev,
                            g_now,
                            g_tri,
                            g_head,
                            g_links,
                            g_color,
                            impulse_add,
                            t,
                        )
                        inward = m * (
                            (-1.0 if dot(m, inward) < 0 else 1.0) / max(norm(m), 1e-12)
                        )
                        vw = vw + wall_speed(g_prev, g_now, g_dt, t, bary)
                    wall = wall + inward
                    walls += 1
        n = gradient.load() * (1.0 / max(norm(gradient.load()), 1e-05))
        if g_theta > 0 and norm(wall) > 1e-05:
            wall = wall * (1.0 / norm(wall))
            tangent = n - wall * dot(n, wall)
            if norm(tangent) > 0.0001:
                tangent = tangent * (1.0 / norm(tangent))
                speed = dot(
                    tangent, velocity.load() - vw * (1.0 / cutlass.Float32(walls))
                )
                angle = g_theta
                if g_hysteresis > 0:
                    apparent = cute.math.acos(min(1.0, max(-1.0, dot(n, wall))))
                    pinned = min(
                        g_theta + g_hysteresis, max(g_theta - g_hysteresis, apparent)
                    )
                    t = sat(abs(speed) / g_wet_speed)
                    angle = pinned + t * (
                        g_theta + cute.math.copysign(g_hysteresis, speed) - pinned
                    )
                n = wall * cute.math.cos(angle) + tangent * cute.math.sin(angle)
        write_rw3(g_normal, i, n)


@aot_kernel("solver_stflip_transport_wall")
@variants(
    WallSpec("normalize"),
    WallSpec("project"),
    WallSpec("diffuse"),
    WallSpec("apply_velocity"),
    WallSpec("normals"),
)
class WallKernel(CuteKernel[WallSpec]):
    @classmethod
    def default_spec(cls) -> WallSpec:
        return WallSpec("normalize")

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name=self.spec.stage,
            tensors=(
                SymbolicTensorSpec("x", "float32", (SymDim("x0"),), 4, "read"),
                SymbolicTensorSpec("v", "float32", (SymDim("v0"),), 4, "read"),
                SymbolicTensorSpec(
                    "render", "float32", (SymDim("render0"),), 4, "read"
                ),
                SymbolicTensorSpec("lag", "float32", (SymDim("lag0"),), 4, "read"),
                SymbolicTensorSpec("prev", "float32", (SymDim("prev0"),), 4, "read"),
                SymbolicTensorSpec("now", "float32", (SymDim("now0"),), 4, "read"),
                SymbolicTensorSpec(
                    "impulse", "float32", (SymDim("impulse0"),), 4, "readwrite"
                ),
                SymbolicTensorSpec("tri", "int32", (SymDim("tri0"),), 4, "read"),
                SymbolicTensorSpec(
                    "faces", "float32", (SymDim("faces0"),), 4, "readwrite"
                ),
                SymbolicTensorSpec(
                    "face_ids", "int32", (SymDim("face_ids0"),), 4, "readwrite"
                ),
                SymbolicTensorSpec("cells", "float32", (SymDim("cells0"),), 4, "read"),
                SymbolicTensorSpec("stats", "int32", (SymDim("stats0"),), 4, "read"),
                SymbolicTensorSpec("sums", "float32", (SymDim("sums0"),), 4, "read"),
                SymbolicTensorSpec("active", "int32", (SymDim("active0"),), 4, "read"),
                SymbolicTensorSpec("head", "int32", (SymDim("head0"),), 4, "read"),
                SymbolicTensorSpec("links", "int32", (SymDim("links0"),), 4, "read"),
                SymbolicTensorSpec("air", "float32", (SymDim("air0"),), 4, "readwrite"),
                SymbolicTensorSpec("tmp", "float32", (SymDim("tmp0"),), 4, "readwrite"),
                SymbolicTensorSpec(
                    "normal", "float32", (SymDim("normal0"),), 4, "readwrite"
                ),
                SymbolicTensorSpec("color", "float32", (SymDim("color0"),), 4, "read"),
                SymbolicTensorSpec(
                    "curvature", "float32", (SymDim("curvature0"),), 4, "read"
                ),
                SymbolicTensorSpec("tiles", "int32", (SymDim("tiles0"),), 4, "read"),
                SymbolicTensorSpec(
                    "ledger", "float32", (SymDim("ledger0"),), 4, "read"
                ),
                SymbolicTensorSpec(
                    "moments", "float32", (SymDim("moments0"),), 4, "read"
                ),
                SymbolicTensorSpec("field", "float32", (SymDim("field0"),), 4, "read"),
                SymbolicTensorSpec(
                    "warm", "float32", (SymDim("warm0"),), 4, "readwrite"
                ),
                SymbolicTensorSpec(
                    "cached", "float32", (SymDim("cached0"),), 4, "read"
                ),
                SymbolicTensorSpec("dirty", "int32", (SymDim("dirty0"),), 4, "read"),
                SymbolicTensorSpec("order", "int32", (SymDim("order0"),), 4, "read"),
                SymbolicTensorSpec(
                    "multiplier", "float32", (SymDim("multiplier0"),), 4, "read"
                ),
                SymbolicTensorSpec("status", "int32", (SymDim("status0"),), 4, "read"),
            ),
            enable_tvm_ffi=False,
        )

    def launch_config(self, workers: int) -> LaunchConfig:
        assert workers > 0
        return LaunchConfig(grid=(workers, 1, 1), block=(128, 1, 1))

    @cute.jit
    def launch(
        self,
        x: CuteTensorLike,
        v: CuteTensorLike,
        render: CuteTensorLike,
        lag: CuteTensorLike,
        prev: CuteTensorLike,
        now: CuteTensorLike,
        impulse: Addressable,
        tri: CuteTensorLike,
        faces: CuteTensorLike,
        face_ids: CuteTensorLike,
        cells: CuteTensorLike,
        stats: CuteTensorLike,
        sums: CuteTensorLike,
        active: CuteTensorLike,
        head: CuteTensorLike,
        links: CuteTensorLike,
        air: CuteTensorLike,
        tmp: CuteTensorLike,
        normal: CuteTensorLike,
        color: CuteTensorLike,
        curvature: CuteTensorLike,
        tiles: CuteTensorLike,
        ledger: CuteTensorLike,
        moments: CuteTensorLike,
        field: CuteTensorLike,
        warm: CuteTensorLike,
        cached: CuteTensorLike,
        dirty: CuteTensorLike,
        order: CuteTensorLike,
        multiplier: CuteTensorLike,
        status: CuteTensorLike,
        n: Int32,
        nx: Int32,
        ny: Int32,
        nz: Int32,
        nt: Int32,
        nv: Int32,
        seed: Int32,
        sparse: Int32,
        sorted_ids: Int32,
        vertical: Int32,
        balanced: Int32,
        cache: Int32,
        warm_start: Int32,
        dt: Float32,
        h: Float32,
        dp: Float32,
        radius: Float32,
        flip: Float32,
        gamma: Float32,
        eta: Float32,
        bx: Float32,
        by: Float32,
        bz: Float32,
        gx: Float32,
        gy: Float32,
        gz: Float32,
        nu: Float32,
        sigma: Float32,
        theta: Float32,
        hysteresis: Float32,
        wet_speed: Float32,
        air_density: Float32,
        slip: Float32,
        k: Int32,
        workers: Int32,
        stream: CuteStreamLike,
    ) -> None:
        x_view: GMemRead[F32] = GMemRead(x, alignment_bytes=4)
        v_view: GMemRead[F32] = GMemRead(v, alignment_bytes=4)
        render_view: GMemRead[F32] = GMemRead(render, alignment_bytes=4)
        lag_view: GMemRead[F32] = GMemRead(lag, alignment_bytes=4)
        prev_view: GMemRead[F32] = GMemRead(prev, alignment_bytes=4)
        now_view: GMemRead[F32] = GMemRead(now, alignment_bytes=4)
        impulse_view: GMemReadWrite[F32] = GMemReadWrite(impulse, alignment_bytes=4)
        tri_view: GMemRead[I32] = GMemRead(tri, alignment_bytes=4)
        faces_view: GMemReadWrite[F32] = GMemReadWrite(faces, alignment_bytes=4)
        face_ids_view: GMemReadWrite[I32] = GMemReadWrite(face_ids, alignment_bytes=4)
        cells_view: GMemRead[F32] = GMemRead(cells, alignment_bytes=4)
        stats_view: GMemRead[I32] = GMemRead(stats, alignment_bytes=4)
        sums_view: GMemRead[F32] = GMemRead(sums, alignment_bytes=4)
        active_view: GMemRead[I32] = GMemRead(active, alignment_bytes=4)
        head_view: GMemRead[I32] = GMemRead(head, alignment_bytes=4)
        links_view: GMemRead[I32] = GMemRead(links, alignment_bytes=4)
        air_view: GMemReadWrite[F32] = GMemReadWrite(air, alignment_bytes=4)
        tmp_view: GMemReadWrite[F32] = GMemReadWrite(tmp, alignment_bytes=4)
        normal_view: GMemReadWrite[F32] = GMemReadWrite(normal, alignment_bytes=4)
        color_view: GMemRead[F32] = GMemRead(color, alignment_bytes=4)
        curvature_view: GMemRead[F32] = GMemRead(curvature, alignment_bytes=4)
        tiles_view: GMemRead[I32] = GMemRead(tiles, alignment_bytes=4)
        ledger_view: GMemRead[F32] = GMemRead(ledger, alignment_bytes=4)
        moments_view: GMemRead[F32] = GMemRead(moments, alignment_bytes=4)
        field_view: GMemRead[F32] = GMemRead(field, alignment_bytes=4)
        warm_view: GMemReadWrite[F32] = GMemReadWrite(warm, alignment_bytes=4)
        cached_view: GMemRead[F32] = GMemRead(cached, alignment_bytes=4)
        dirty_view: GMemRead[I32] = GMemRead(dirty, alignment_bytes=4)
        order_view: GMemRead[I32] = GMemRead(order, alignment_bytes=4)
        multiplier_view: GMemRead[F32] = GMemRead(multiplier, alignment_bytes=4)
        status_view: GMemRead[I32] = GMemRead(status, alignment_bytes=4)
        impulse_component = ImpulseAdd(self.spec, impulse.iterator)
        self.kernel(
            x_view,
            v_view,
            render_view,
            lag_view,
            prev_view,
            now_view,
            impulse_view,
            tri_view,
            faces_view,
            face_ids_view,
            cells_view,
            stats_view,
            sums_view,
            active_view,
            head_view,
            links_view,
            air_view,
            tmp_view,
            normal_view,
            color_view,
            curvature_view,
            tiles_view,
            ledger_view,
            moments_view,
            field_view,
            warm_view,
            cached_view,
            dirty_view,
            order_view,
            multiplier_view,
            status_view,
            n,
            nx,
            ny,
            nz,
            nt,
            nv,
            seed,
            sparse,
            sorted_ids,
            vertical,
            balanced,
            cache,
            warm_start,
            dt,
            h,
            dp,
            radius,
            flip,
            gamma,
            eta,
            bx,
            by,
            bz,
            gx,
            gy,
            gz,
            nu,
            sigma,
            theta,
            hysteresis,
            wet_speed,
            air_density,
            slip,
            k,
            workers,
            impulse_component,
        ).launch(grid=(workers, 1, 1), block=(128, 1, 1), stream=stream)

    @cute.kernel
    def kernel(
        self,
        x: GMemRead[F32],
        v: GMemRead[F32],
        render: GMemRead[F32],
        lag: GMemRead[F32],
        prev: GMemRead[F32],
        now: GMemRead[F32],
        impulse: GMemReadWrite[F32],
        tri: GMemRead[I32],
        faces: GMemReadWrite[F32],
        face_ids: GMemReadWrite[I32],
        cells: GMemRead[F32],
        stats: GMemRead[I32],
        sums: GMemRead[F32],
        active: GMemRead[I32],
        head: GMemRead[I32],
        links: GMemRead[I32],
        air: GMemReadWrite[F32],
        tmp: GMemReadWrite[F32],
        normal: GMemReadWrite[F32],
        color: GMemRead[F32],
        curvature: GMemRead[F32],
        tiles: GMemRead[I32],
        ledger: GMemRead[F32],
        moments: GMemRead[F32],
        field: GMemRead[F32],
        warm: GMemReadWrite[F32],
        cached: GMemRead[F32],
        dirty: GMemRead[I32],
        order: GMemRead[I32],
        multiplier: GMemRead[F32],
        status: GMemRead[I32],
        n: Int32,
        nx: Int32,
        ny: Int32,
        nz: Int32,
        nt: Int32,
        nv: Int32,
        seed: Int32,
        sparse: Int32,
        sorted_ids: Int32,
        vertical: Int32,
        balanced: Int32,
        cache: Int32,
        warm_start: Int32,
        dt: Float32,
        h: Float32,
        dp: Float32,
        radius: Float32,
        flip: Float32,
        gamma: Float32,
        eta: Float32,
        bx: Float32,
        by: Float32,
        bz: Float32,
        gx: Float32,
        gy: Float32,
        gz: Float32,
        nu: Float32,
        sigma: Float32,
        theta: Float32,
        hysteresis: Float32,
        wet_speed: Float32,
        air_density: Float32,
        slip: Float32,
        k: Int32,
        workers: Int32,
        impulse_component: ImpulseAdd,
    ) -> None:
        impulse_add: GMemWrite[F32] = GMemWrite(impulse_component, alignment_bytes=4)
        op = cutlass.const_expr(self.spec.stage)
        lane, block = cute.arch.thread_idx()[0], cute.arch.block_idx()[0]
        size = nx * ny * nz
        end = tiles.load(0) if sparse != 0 else (size + 127) // 128
        for tile in cutlass.range(block, end, workers):
            i = tile * 128 + lane
            if sparse != 0:
                count = ((nx + 7) // 8) * ((ny + 3) // 4) * ((nz + 3) // 4)
                base = tiles.load(1 + count + tile)
                dx, dy, dz = lane % 8, lane // 8 % 4, lane // 32
                i = size
                if base % nx + dx < nx and base // nx % ny + dy < ny:
                    i = base + dx + nx * (dy + ny * dz)
            if i < size:
                if cutlass.const_expr(op == "normalize"):
                    normalize(
                        nx,
                        ny,
                        nz,
                        nt,
                        dt,
                        h,
                        eta,
                        gx,
                        gy,
                        gz,
                        air_density,
                        warm_start,
                        nu,
                        k,
                        slip,
                        theta,
                        hysteresis,
                        wet_speed,
                        faces,
                        face_ids,
                        cells,
                        air,
                        normal,
                        tmp,
                        warm,
                        prev,
                        now,
                        tri,
                        head,
                        links,
                        color,
                        impulse_add,
                        i,
                    )
                elif cutlass.const_expr(op == "project"):
                    project(
                        nx,
                        ny,
                        nz,
                        nt,
                        dt,
                        h,
                        eta,
                        gx,
                        gy,
                        gz,
                        air_density,
                        warm_start,
                        nu,
                        k,
                        slip,
                        theta,
                        hysteresis,
                        wet_speed,
                        faces,
                        face_ids,
                        cells,
                        air,
                        normal,
                        tmp,
                        warm,
                        prev,
                        now,
                        tri,
                        head,
                        links,
                        color,
                        impulse_add,
                        i,
                    )
                elif cutlass.const_expr(op == "diffuse"):
                    diffuse(
                        nx,
                        ny,
                        nz,
                        nt,
                        dt,
                        h,
                        eta,
                        gx,
                        gy,
                        gz,
                        air_density,
                        warm_start,
                        nu,
                        k,
                        slip,
                        theta,
                        hysteresis,
                        wet_speed,
                        faces,
                        face_ids,
                        cells,
                        air,
                        normal,
                        tmp,
                        warm,
                        prev,
                        now,
                        tri,
                        head,
                        links,
                        color,
                        impulse_add,
                        i,
                    )
                elif cutlass.const_expr(op == "apply_velocity"):
                    apply_velocity(
                        nx,
                        ny,
                        nz,
                        nt,
                        dt,
                        h,
                        eta,
                        gx,
                        gy,
                        gz,
                        air_density,
                        warm_start,
                        nu,
                        k,
                        slip,
                        theta,
                        hysteresis,
                        wet_speed,
                        faces,
                        face_ids,
                        cells,
                        air,
                        normal,
                        tmp,
                        warm,
                        prev,
                        now,
                        tri,
                        head,
                        links,
                        color,
                        impulse_add,
                        i,
                    )
                else:
                    normals(
                        nx,
                        ny,
                        nz,
                        nt,
                        dt,
                        h,
                        eta,
                        gx,
                        gy,
                        gz,
                        air_density,
                        warm_start,
                        nu,
                        k,
                        slip,
                        theta,
                        hysteresis,
                        wet_speed,
                        faces,
                        face_ids,
                        cells,
                        air,
                        normal,
                        tmp,
                        warm,
                        prev,
                        now,
                        tri,
                        head,
                        links,
                        color,
                        impulse_add,
                        i,
                    )
