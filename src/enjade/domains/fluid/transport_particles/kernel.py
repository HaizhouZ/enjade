"""Particle sampling, projection and swept wall collisions."""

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

from enjade.backend.device.components import AtomicFlags
from enjade.backend.device.spec import Addressable
from enjade.backend.math.common import dot
from enjade.core.geometry.accd.common import point_triangle, triangle_interval
from enjade.core.operators._stflip_math.common import norm, sat, unit, vec, weight
from enjade.domains.fluid.transport_particles.components import Exchange, FloatAdd
from enjade.domains.fluid.transport_particles.spec import ParticleSpec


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
def at3(nx: Int32, ny: Int32, nz: Int32, h: Float32, p: TensorSSA) -> int | Integer:
    x = min(nx - 1, max(0, cutlass.Int32(cute.math.floor(p[0] / h)) + 1))
    y = min(ny - 1, max(0, cutlass.Int32(cute.math.floor(p[1] / h)) + 1))
    z = min(nz - 1, max(0, cutlass.Int32(cute.math.floor(p[2] / h)) + 1))
    return index3(nx, ny, x, y, z)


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
def _jitter(seed: int | Integer) -> float | Float:
    x = cutlass.Uint32(seed)
    x ^= x >> 16
    x *= cutlass.Uint32(2146121005)
    x ^= x >> 15
    x *= cutlass.Uint32(2221713035)
    x ^= x >> 16
    return cutlass.Float32(x >> 8) * 5.960464477539063e-08 - 0.5


@common_kernel
@cute.jit
def _motion(
    g_active: GMemReadWrite[I32],
    g_balanced: Int32,
    g_bx: Float32,
    g_by: Float32,
    g_bz: Float32,
    g_cache: Int32,
    g_dp: Float32,
    g_dt: Float32,
    g_face_ids: GMemRead[I32],
    g_faces: GMemRead[F32],
    g_flip: Float32,
    g_gamma: Float32,
    g_gx: Float32,
    g_gy: Float32,
    g_gz: Float32,
    g_h: Float32,
    g_head: GMemRead[I32],
    g_lag: GMemReadWrite[F32],
    g_links: GMemRead[I32],
    g_multiplier: GMemReadWrite[F32],
    g_now: GMemRead[F32],
    g_nt: Int32,
    g_nx: Int32,
    g_ny: Int32,
    g_nz: Int32,
    g_prev: GMemRead[F32],
    g_radius: Float32,
    g_render: GMemReadWrite[F32],
    g_seed: Int32,
    g_sparse: Int32,
    g_stats: GMemReadWrite[I32],
    g_tri: GMemRead[I32],
    g_v: GMemReadWrite[F32],
    g_x: GMemReadWrite[F32],
    active_exchange: GMemRead[I32],
    stats_flag: GMemWrite[I32],
    impulse_add: GMemWrite[F32],
    k: int | Integer,
) -> TensorSSA:
    return read_f3(g_now, k) - read_f3(g_prev, k)


@common_kernel
@cute.jit
def _vertex(
    g_active: GMemReadWrite[I32],
    g_balanced: Int32,
    g_bx: Float32,
    g_by: Float32,
    g_bz: Float32,
    g_cache: Int32,
    g_dp: Float32,
    g_dt: Float32,
    g_face_ids: GMemRead[I32],
    g_faces: GMemRead[F32],
    g_flip: Float32,
    g_gamma: Float32,
    g_gx: Float32,
    g_gy: Float32,
    g_gz: Float32,
    g_h: Float32,
    g_head: GMemRead[I32],
    g_lag: GMemReadWrite[F32],
    g_links: GMemRead[I32],
    g_multiplier: GMemReadWrite[F32],
    g_now: GMemRead[F32],
    g_nt: Int32,
    g_nx: Int32,
    g_ny: Int32,
    g_nz: Int32,
    g_prev: GMemRead[F32],
    g_radius: Float32,
    g_render: GMemReadWrite[F32],
    g_seed: Int32,
    g_sparse: Int32,
    g_stats: GMemReadWrite[I32],
    g_tri: GMemRead[I32],
    g_v: GMemReadWrite[F32],
    g_x: GMemReadWrite[F32],
    active_exchange: GMemRead[I32],
    stats_flag: GMemWrite[I32],
    impulse_add: GMemWrite[F32],
    k: int | Integer,
    t: float | Float,
) -> TensorSSA:
    return (
        read_f3(g_prev, k)
        + _motion(
            g_active,
            g_balanced,
            g_bx,
            g_by,
            g_bz,
            g_cache,
            g_dp,
            g_dt,
            g_face_ids,
            g_faces,
            g_flip,
            g_gamma,
            g_gx,
            g_gy,
            g_gz,
            g_h,
            g_head,
            g_lag,
            g_links,
            g_multiplier,
            g_now,
            g_nt,
            g_nx,
            g_ny,
            g_nz,
            g_prev,
            g_radius,
            g_render,
            g_seed,
            g_sparse,
            g_stats,
            g_tri,
            g_v,
            g_x,
            active_exchange,
            stats_flag,
            impulse_add,
            k,
        )
        * t
    )


@common_kernel
@cute.jit
def constrain(
    g_active: GMemReadWrite[I32],
    g_balanced: Int32,
    g_bx: Float32,
    g_by: Float32,
    g_bz: Float32,
    g_cache: Int32,
    g_dp: Float32,
    g_dt: Float32,
    g_face_ids: GMemRead[I32],
    g_faces: GMemRead[F32],
    g_flip: Float32,
    g_gamma: Float32,
    g_gx: Float32,
    g_gy: Float32,
    g_gz: Float32,
    g_h: Float32,
    g_head: GMemRead[I32],
    g_lag: GMemReadWrite[F32],
    g_links: GMemRead[I32],
    g_multiplier: GMemReadWrite[F32],
    g_now: GMemRead[F32],
    g_nt: Int32,
    g_nx: Int32,
    g_ny: Int32,
    g_nz: Int32,
    g_prev: GMemRead[F32],
    g_radius: Float32,
    g_render: GMemReadWrite[F32],
    g_seed: Int32,
    g_sparse: Int32,
    g_stats: GMemReadWrite[I32],
    g_tri: GMemRead[I32],
    g_v: GMemReadWrite[F32],
    g_x: GMemReadWrite[F32],
    active_exchange: GMemRead[I32],
    stats_flag: GMemWrite[I32],
    impulse_add: GMemWrite[F32],
    start: TensorSSA,
    end: TensorSSA,
    velocity: TensorSSA,
    t0: float | Float,
    t1: float | Float,
    feedback: Constexpr[bool],
) -> tuple[TensorSSA, TensorSSA]:
    if g_nt != 0:
        iteration = cutlass.Int32(0)
        first = g_head.load(at3(g_nx, g_ny, g_nz, g_h, start))
        running = first >= 0
        while iteration < 4 and running:
            best, depth = (cutlass.Int32(-1), cutlass.Float32(0))
            normal, bary, wall = (vec(0, 0, 0), vec(0, 0, 0), vec(0, 0, 0))
            link = first
            while link >= 0:
                tri = g_links.load(2 * link)
                face = read_i3(g_tri, tri)
                d, n, w = point_triangle(
                    start,
                    end,
                    _vertex(
                        g_active,
                        g_balanced,
                        g_bx,
                        g_by,
                        g_bz,
                        g_cache,
                        g_dp,
                        g_dt,
                        g_face_ids,
                        g_faces,
                        g_flip,
                        g_gamma,
                        g_gx,
                        g_gy,
                        g_gz,
                        g_h,
                        g_head,
                        g_lag,
                        g_links,
                        g_multiplier,
                        g_now,
                        g_nt,
                        g_nx,
                        g_ny,
                        g_nz,
                        g_prev,
                        g_radius,
                        g_render,
                        g_seed,
                        g_sparse,
                        g_stats,
                        g_tri,
                        g_v,
                        g_x,
                        active_exchange,
                        stats_flag,
                        impulse_add,
                        face[0],
                        t0,
                    ),
                    _vertex(
                        g_active,
                        g_balanced,
                        g_bx,
                        g_by,
                        g_bz,
                        g_cache,
                        g_dp,
                        g_dt,
                        g_face_ids,
                        g_faces,
                        g_flip,
                        g_gamma,
                        g_gx,
                        g_gy,
                        g_gz,
                        g_h,
                        g_head,
                        g_lag,
                        g_links,
                        g_multiplier,
                        g_now,
                        g_nt,
                        g_nx,
                        g_ny,
                        g_nz,
                        g_prev,
                        g_radius,
                        g_render,
                        g_seed,
                        g_sparse,
                        g_stats,
                        g_tri,
                        g_v,
                        g_x,
                        active_exchange,
                        stats_flag,
                        impulse_add,
                        face[1],
                        t0,
                    ),
                    _vertex(
                        g_active,
                        g_balanced,
                        g_bx,
                        g_by,
                        g_bz,
                        g_cache,
                        g_dp,
                        g_dt,
                        g_face_ids,
                        g_faces,
                        g_flip,
                        g_gamma,
                        g_gx,
                        g_gy,
                        g_gz,
                        g_h,
                        g_head,
                        g_lag,
                        g_links,
                        g_multiplier,
                        g_now,
                        g_nt,
                        g_nx,
                        g_ny,
                        g_nz,
                        g_prev,
                        g_radius,
                        g_render,
                        g_seed,
                        g_sparse,
                        g_stats,
                        g_tri,
                        g_v,
                        g_x,
                        active_exchange,
                        stats_flag,
                        impulse_add,
                        face[2],
                        t0,
                    ),
                    _vertex(
                        g_active,
                        g_balanced,
                        g_bx,
                        g_by,
                        g_bz,
                        g_cache,
                        g_dp,
                        g_dt,
                        g_face_ids,
                        g_faces,
                        g_flip,
                        g_gamma,
                        g_gx,
                        g_gy,
                        g_gz,
                        g_h,
                        g_head,
                        g_lag,
                        g_links,
                        g_multiplier,
                        g_now,
                        g_nt,
                        g_nx,
                        g_ny,
                        g_nz,
                        g_prev,
                        g_radius,
                        g_render,
                        g_seed,
                        g_sparse,
                        g_stats,
                        g_tri,
                        g_v,
                        g_x,
                        active_exchange,
                        stats_flag,
                        impulse_add,
                        face[0],
                        t1,
                    ),
                    _vertex(
                        g_active,
                        g_balanced,
                        g_bx,
                        g_by,
                        g_bz,
                        g_cache,
                        g_dp,
                        g_dt,
                        g_face_ids,
                        g_faces,
                        g_flip,
                        g_gamma,
                        g_gx,
                        g_gy,
                        g_gz,
                        g_h,
                        g_head,
                        g_lag,
                        g_links,
                        g_multiplier,
                        g_now,
                        g_nt,
                        g_nx,
                        g_ny,
                        g_nz,
                        g_prev,
                        g_radius,
                        g_render,
                        g_seed,
                        g_sparse,
                        g_stats,
                        g_tri,
                        g_v,
                        g_x,
                        active_exchange,
                        stats_flag,
                        impulse_add,
                        face[1],
                        t1,
                    ),
                    _vertex(
                        g_active,
                        g_balanced,
                        g_bx,
                        g_by,
                        g_bz,
                        g_cache,
                        g_dp,
                        g_dt,
                        g_face_ids,
                        g_faces,
                        g_flip,
                        g_gamma,
                        g_gx,
                        g_gy,
                        g_gz,
                        g_h,
                        g_head,
                        g_lag,
                        g_links,
                        g_multiplier,
                        g_now,
                        g_nt,
                        g_nx,
                        g_ny,
                        g_nz,
                        g_prev,
                        g_radius,
                        g_render,
                        g_seed,
                        g_sparse,
                        g_stats,
                        g_tri,
                        g_v,
                        g_x,
                        active_exchange,
                        stats_flag,
                        impulse_add,
                        face[2],
                        t1,
                    ),
                    g_radius,
                )
                if d > depth:
                    depth, best = (d, tri)
                    normal, bary, wall = (
                        n,
                        w,
                        wall_speed(g_prev, g_now, g_dt, face, w),
                    )
                link = g_links.load(2 * link + 1)
            if best < 0:
                running = False
            else:
                end = end + normal * (depth + 1e-07)
                dv = normal * min(0.0, dot(velocity - wall, normal))
                if cutlass.const_expr(feedback):
                    react(
                        impulse_add,
                        read_i3(g_tri, best),
                        bary,
                        dv * (1000.0 * g_dp * g_dp * g_dp),
                    )
                velocity = velocity - dv
            iteration += 1
    projected = cute.make_rmem_tensor(cute.make_layout((3,)), cutlass.Float32)
    result = cute.make_rmem_tensor(cute.make_layout((3,)), cutlass.Float32)
    for a in cutlass.range_constexpr(3):
        p, speed = (end[a], velocity[a])
        high = (g_bx, g_by, g_bz)[int(a)] - g_radius
        if p < g_radius:
            p, speed = (g_radius, max(speed, 0.0))
        if p > high:
            p, speed = (high, min(speed, 0.0))
        projected[a], result[a] = (p, speed)
    return (projected.load(), result.load())


@common_kernel
@cute.jit
def near_mesh(
    g_active: GMemReadWrite[I32],
    g_balanced: Int32,
    g_bx: Float32,
    g_by: Float32,
    g_bz: Float32,
    g_cache: Int32,
    g_dp: Float32,
    g_dt: Float32,
    g_face_ids: GMemRead[I32],
    g_faces: GMemRead[F32],
    g_flip: Float32,
    g_gamma: Float32,
    g_gx: Float32,
    g_gy: Float32,
    g_gz: Float32,
    g_h: Float32,
    g_head: GMemRead[I32],
    g_lag: GMemReadWrite[F32],
    g_links: GMemRead[I32],
    g_multiplier: GMemReadWrite[F32],
    g_now: GMemRead[F32],
    g_nt: Int32,
    g_nx: Int32,
    g_ny: Int32,
    g_nz: Int32,
    g_prev: GMemRead[F32],
    g_radius: Float32,
    g_render: GMemReadWrite[F32],
    g_seed: Int32,
    g_sparse: Int32,
    g_stats: GMemReadWrite[I32],
    g_tri: GMemRead[I32],
    g_v: GMemReadWrite[F32],
    g_x: GMemReadWrite[F32],
    active_exchange: GMemRead[I32],
    stats_flag: GMemWrite[I32],
    impulse_add: GMemWrite[F32],
    p: TensorSSA,
) -> bool | Boolean:
    cell = at3(g_nx, g_ny, g_nz, g_h, p)
    link = g_head.load(cell)
    nearby = cutlass.Boolean(False)
    while link >= 0 and (not nearby):
        nearby = True
        if g_cache != 0:
            tri = g_links.load(2 * link)
            x = center3(g_nx, g_ny, g_h, cell)
            for a in cutlass.range_constexpr(3):
                lo, hi = triangle_interval(g_prev, g_now, g_tri, tri, a)
                d = g_radius + 1.05 * g_h
                if x[a] < lo - d or x[a] > hi + d:
                    nearby = False
        link = g_links.load(2 * link + 1)
    return nearby


@common_kernel
@cute.jit
def _sample(
    g_active: GMemReadWrite[I32],
    g_balanced: Int32,
    g_bx: Float32,
    g_by: Float32,
    g_bz: Float32,
    g_cache: Int32,
    g_dp: Float32,
    g_dt: Float32,
    g_face_ids: GMemRead[I32],
    g_faces: GMemRead[F32],
    g_flip: Float32,
    g_gamma: Float32,
    g_gx: Float32,
    g_gy: Float32,
    g_gz: Float32,
    g_h: Float32,
    g_head: GMemRead[I32],
    g_lag: GMemReadWrite[F32],
    g_links: GMemRead[I32],
    g_multiplier: GMemReadWrite[F32],
    g_now: GMemRead[F32],
    g_nt: Int32,
    g_nx: Int32,
    g_ny: Int32,
    g_nz: Int32,
    g_prev: GMemRead[F32],
    g_radius: Float32,
    g_render: GMemReadWrite[F32],
    g_seed: Int32,
    g_sparse: Int32,
    g_stats: GMemReadWrite[I32],
    g_tri: GMemRead[I32],
    g_v: GMemReadWrite[F32],
    g_x: GMemReadWrite[F32],
    active_exchange: GMemRead[I32],
    stats_flag: GMemWrite[I32],
    impulse_add: GMemWrite[F32],
    pos: TensorSSA,
    fallback: TensorSSA,
    delta: TensorSSA,
    feedback: Constexpr[bool],
) -> tuple[TensorSSA, TensorSSA]:
    x = pos * (1.0 / g_h) + 0.5
    out = cute.make_rmem_tensor(cute.make_layout((3,)), cutlass.Float32)
    change = cute.make_rmem_tensor(cute.make_layout((3,)), cutlass.Float32)
    out.store(fallback)
    change.store(delta)
    for a in cutlass.range(3):
        p = x + unit(a) * 0.5
        l = cutlass.Int32(cute.math.floor(p[0]))
        m = cutlass.Int32(cute.math.floor(p[1]))
        n = cutlass.Int32(cute.math.floor(p[2]))
        w, total, diff = (cutlass.Float32(0), cutlass.Float32(0), cutlass.Float32(0))
        for k in cutlass.range(8):
            u, b, c = (l + (k & 1), m + (k >> 1 & 1), n + (k >> 2))
            if (
                u >= 0
                and b >= 0
                and (c >= 0)
                and (u < g_nx)
                and (b < g_ny)
                and (c < g_nz)
            ):
                j = index3(g_nx, g_ny, u, b, c)
                f = 27 * j + 9 * a
                bary = read_f3(g_faces, 9 * j + 3 * a + 2)
                absent = (
                    g_sparse != 0
                    and g_face_ids.load(f + 5) == 0
                    and (dot(bary, bary) == 0)
                )
                if g_faces.load(f) > 1e-09 or (
                    g_faces.load(f + 4) == 0 and (not absent)
                ):
                    t = weight(p - vec(u, b, c))
                    total += t * g_faces.load(f + 3)
                    w += t
                    diff += t * (g_faces.load(f + 3) - g_faces.load(f + 2))
        if w > 1e-06:
            out[a] = total / w
            if cutlass.const_expr(feedback):
                change[a] = diff / w
                if g_nt != 0:
                    for k in cutlass.range(8):
                        u, b, c = (l + (k & 1), m + (k >> 1 & 1), n + (k >> 2))
                        if (
                            u >= 0
                            and b >= 0
                            and (c >= 0)
                            and (u < g_nx)
                            and (b < g_ny)
                            and (c < g_nz)
                        ):
                            j = index3(g_nx, g_ny, u, b, c)
                            f = 27 * j + 9 * a
                            bary = read_f3(g_faces, 9 * j + 3 * a + 2)
                            tri = g_face_ids.load(f + 5)
                            if tri >= 0 and dot(bary, bary) != 0:
                                t = weight(p - vec(u, b, c)) / w
                                dv = (
                                    g_faces.load(f + 2)
                                    + g_dt * vec(g_gx, g_gy, g_gz)[a]
                                    - g_faces.load(f + 3)
                                )
                                react(
                                    impulse_add,
                                    read_i3(g_tri, tri),
                                    bary,
                                    unit(a) * (dv * t * 1000.0 * g_dp * g_dp * g_dp),
                                )
    return (out.load(), change.load())


@common_kernel
@cute.jit
def _velocity(
    g_active: GMemReadWrite[I32],
    g_balanced: Int32,
    g_bx: Float32,
    g_by: Float32,
    g_bz: Float32,
    g_cache: Int32,
    g_dp: Float32,
    g_dt: Float32,
    g_face_ids: GMemRead[I32],
    g_faces: GMemRead[F32],
    g_flip: Float32,
    g_gamma: Float32,
    g_gx: Float32,
    g_gy: Float32,
    g_gz: Float32,
    g_h: Float32,
    g_head: GMemRead[I32],
    g_lag: GMemReadWrite[F32],
    g_links: GMemRead[I32],
    g_multiplier: GMemReadWrite[F32],
    g_now: GMemRead[F32],
    g_nt: Int32,
    g_nx: Int32,
    g_ny: Int32,
    g_nz: Int32,
    g_prev: GMemRead[F32],
    g_radius: Float32,
    g_render: GMemReadWrite[F32],
    g_seed: Int32,
    g_sparse: Int32,
    g_stats: GMemReadWrite[I32],
    g_tri: GMemRead[I32],
    g_v: GMemReadWrite[F32],
    g_x: GMemReadWrite[F32],
    active_exchange: GMemRead[I32],
    stats_flag: GMemWrite[I32],
    impulse_add: GMemWrite[F32],
    x: TensorSSA,
    v: TensorSSA,
) -> TensorSSA:
    speed, _ = _sample(
        g_active,
        g_balanced,
        g_bx,
        g_by,
        g_bz,
        g_cache,
        g_dp,
        g_dt,
        g_face_ids,
        g_faces,
        g_flip,
        g_gamma,
        g_gx,
        g_gy,
        g_gz,
        g_h,
        g_head,
        g_lag,
        g_links,
        g_multiplier,
        g_now,
        g_nt,
        g_nx,
        g_ny,
        g_nz,
        g_prev,
        g_radius,
        g_render,
        g_seed,
        g_sparse,
        g_stats,
        g_tri,
        g_v,
        g_x,
        active_exchange,
        stats_flag,
        impulse_add,
        x,
        v,
        v,
        False,
    )
    return speed


@common_kernel
@cute.jit
def advect(
    g_active: GMemReadWrite[I32],
    g_balanced: Int32,
    g_bx: Float32,
    g_by: Float32,
    g_bz: Float32,
    g_cache: Int32,
    g_dp: Float32,
    g_dt: Float32,
    g_face_ids: GMemRead[I32],
    g_faces: GMemRead[F32],
    g_flip: Float32,
    g_gamma: Float32,
    g_gx: Float32,
    g_gy: Float32,
    g_gz: Float32,
    g_h: Float32,
    g_head: GMemRead[I32],
    g_lag: GMemReadWrite[F32],
    g_links: GMemRead[I32],
    g_multiplier: GMemReadWrite[F32],
    g_now: GMemRead[F32],
    g_nt: Int32,
    g_nx: Int32,
    g_ny: Int32,
    g_nz: Int32,
    g_prev: GMemRead[F32],
    g_radius: Float32,
    g_render: GMemReadWrite[F32],
    g_seed: Int32,
    g_sparse: Int32,
    g_stats: GMemReadWrite[I32],
    g_tri: GMemRead[I32],
    g_v: GMemReadWrite[F32],
    g_x: GMemReadWrite[F32],
    active_exchange: GMemRead[I32],
    stats_flag: GMemWrite[I32],
    impulse_add: GMemWrite[F32],
    i: int | Integer,
) -> None:
    x, v = (read_rw3(g_x, i), read_rw3(g_v, i))
    dv = vec(g_gx, g_gy, g_gz) * g_dt
    pic, dv = _sample(
        g_active,
        g_balanced,
        g_bx,
        g_by,
        g_bz,
        g_cache,
        g_dp,
        g_dt,
        g_face_ids,
        g_faces,
        g_flip,
        g_gamma,
        g_gx,
        g_gy,
        g_gz,
        g_h,
        g_head,
        g_lag,
        g_links,
        g_multiplier,
        g_now,
        g_nt,
        g_nx,
        g_ny,
        g_nz,
        g_prev,
        g_radius,
        g_render,
        g_seed,
        g_sparse,
        g_stats,
        g_tri,
        g_v,
        g_x,
        active_exchange,
        stats_flag,
        impulse_add,
        x,
        v + dv,
        dv,
        True,
    )
    v = pic * (1.0 - g_flip) + (v + dv) * g_flip
    cfl = sat(norm(v) * g_dt / g_h)
    gamma = g_gamma * cfl * cfl * (3.0 - 2.0 * cfl)
    if g_nt != 0:
        near_mesh_active = near_mesh(
            g_active,
            g_balanced,
            g_bx,
            g_by,
            g_bz,
            g_cache,
            g_dp,
            g_dt,
            g_face_ids,
            g_faces,
            g_flip,
            g_gamma,
            g_gx,
            g_gy,
            g_gz,
            g_h,
            g_head,
            g_lag,
            g_links,
            g_multiplier,
            g_now,
            g_nt,
            g_nx,
            g_ny,
            g_nz,
            g_prev,
            g_radius,
            g_render,
            g_seed,
            g_sparse,
            g_stats,
            g_tri,
            g_v,
            g_x,
            active_exchange,
            stats_flag,
            impulse_add,
            x,
        )
        if near_mesh_active:
            gamma = 0.0
    seed = (
        cutlass.Uint32(i)
        + cutlass.Uint32(g_stats.load(3)) * cutlass.Uint32(2654435769)
        + cutlass.Uint32(g_seed)
    )
    dt = min(2.0 * g_dt, max(0.0, g_dt + g_lag.load(i) + g_dt * gamma * _jitter(seed)))
    lag = g_dt + g_lag.load(i) - dt
    time, sub = (cutlass.Float32(0), cutlass.Int32(0))
    while sub == 0 or (time < dt - 1e-09 and sub <= 128):
        speed = pic
        if sub != 0:
            speed = _velocity(
                g_active,
                g_balanced,
                g_bx,
                g_by,
                g_bz,
                g_cache,
                g_dp,
                g_dt,
                g_face_ids,
                g_faces,
                g_flip,
                g_gamma,
                g_gx,
                g_gy,
                g_gz,
                g_h,
                g_head,
                g_lag,
                g_links,
                g_multiplier,
                g_now,
                g_nt,
                g_nx,
                g_ny,
                g_nz,
                g_prev,
                g_radius,
                g_render,
                g_seed,
                g_sparse,
                g_stats,
                g_tri,
                g_v,
                g_x,
                active_exchange,
                stats_flag,
                impulse_add,
                x,
                v,
            )
        step = min(dt - time, 0.42 * g_h / max(norm(speed), 1e-08))
        mid = _velocity(
            g_active,
            g_balanced,
            g_bx,
            g_by,
            g_bz,
            g_cache,
            g_dp,
            g_dt,
            g_face_ids,
            g_faces,
            g_flip,
            g_gamma,
            g_gx,
            g_gy,
            g_gz,
            g_h,
            g_head,
            g_lag,
            g_links,
            g_multiplier,
            g_now,
            g_nt,
            g_nx,
            g_ny,
            g_nz,
            g_prev,
            g_radius,
            g_render,
            g_seed,
            g_sparse,
            g_stats,
            g_tri,
            g_v,
            g_x,
            active_exchange,
            stats_flag,
            impulse_add,
            x + speed * (0.5 * step),
            v,
        )
        step = min(step, 0.45 * g_h / max(norm(mid), 1e-08))
        t0 = time / dt if dt > 0 else 0.0
        t1 = (time + step) / dt if dt > 0 else 1.0
        x, v = constrain(
            g_active,
            g_balanced,
            g_bx,
            g_by,
            g_bz,
            g_cache,
            g_dp,
            g_dt,
            g_face_ids,
            g_faces,
            g_flip,
            g_gamma,
            g_gx,
            g_gy,
            g_gz,
            g_h,
            g_head,
            g_lag,
            g_links,
            g_multiplier,
            g_now,
            g_nt,
            g_nx,
            g_ny,
            g_nz,
            g_prev,
            g_radius,
            g_render,
            g_seed,
            g_sparse,
            g_stats,
            g_tri,
            g_v,
            g_x,
            active_exchange,
            stats_flag,
            impulse_add,
            x,
            x + mid * step,
            v,
            t0,
            t1,
            True,
        )
        time += step
        sub += 1
    if sub > 128:
        stats_flag.store(cutlass.Int32(2), 0 + 2)
    elif not cute.math.isfinite(dot(x, x) + dot(v, v)):
        stats_flag.store(cutlass.Int32(4), 0 + 2)
    else:
        write_rw3(g_x, i, x)
        write_rw3(g_v, i, v)
        g_lag.store(lag, i)


@common_kernel
@cute.jit
def _synced(
    g_active: GMemReadWrite[I32],
    g_balanced: Int32,
    g_bx: Float32,
    g_by: Float32,
    g_bz: Float32,
    g_cache: Int32,
    g_dp: Float32,
    g_dt: Float32,
    g_face_ids: GMemRead[I32],
    g_faces: GMemRead[F32],
    g_flip: Float32,
    g_gamma: Float32,
    g_gx: Float32,
    g_gy: Float32,
    g_gz: Float32,
    g_h: Float32,
    g_head: GMemRead[I32],
    g_lag: GMemReadWrite[F32],
    g_links: GMemRead[I32],
    g_multiplier: GMemReadWrite[F32],
    g_now: GMemRead[F32],
    g_nt: Int32,
    g_nx: Int32,
    g_ny: Int32,
    g_nz: Int32,
    g_prev: GMemRead[F32],
    g_radius: Float32,
    g_render: GMemReadWrite[F32],
    g_seed: Int32,
    g_sparse: Int32,
    g_stats: GMemReadWrite[I32],
    g_tri: GMemRead[I32],
    g_v: GMemReadWrite[F32],
    g_x: GMemReadWrite[F32],
    active_exchange: GMemRead[I32],
    stats_flag: GMemWrite[I32],
    impulse_add: GMemWrite[F32],
    i: int | Integer,
) -> TensorSSA:
    x = read_rw3(g_x, i)
    if g_balanced != 0:
        x = x + read_rw3(g_v, i) * g_lag.load(i)
    return x


@common_kernel
@cute.jit
def bin_water(
    g_active: GMemReadWrite[I32],
    g_balanced: Int32,
    g_bx: Float32,
    g_by: Float32,
    g_bz: Float32,
    g_cache: Int32,
    g_dp: Float32,
    g_dt: Float32,
    g_face_ids: GMemRead[I32],
    g_faces: GMemRead[F32],
    g_flip: Float32,
    g_gamma: Float32,
    g_gx: Float32,
    g_gy: Float32,
    g_gz: Float32,
    g_h: Float32,
    g_head: GMemRead[I32],
    g_lag: GMemReadWrite[F32],
    g_links: GMemRead[I32],
    g_multiplier: GMemReadWrite[F32],
    g_now: GMemRead[F32],
    g_nt: Int32,
    g_nx: Int32,
    g_ny: Int32,
    g_nz: Int32,
    g_prev: GMemRead[F32],
    g_radius: Float32,
    g_render: GMemReadWrite[F32],
    g_seed: Int32,
    g_sparse: Int32,
    g_stats: GMemReadWrite[I32],
    g_tri: GMemRead[I32],
    g_v: GMemReadWrite[F32],
    g_x: GMemReadWrite[F32],
    active_exchange: GMemRead[I32],
    stats_flag: GMemWrite[I32],
    impulse_add: GMemWrite[F32],
    i: int | Integer,
) -> None:
    cell = at3(
        g_nx,
        g_ny,
        g_nz,
        g_h,
        _synced(
            g_active,
            g_balanced,
            g_bx,
            g_by,
            g_bz,
            g_cache,
            g_dp,
            g_dt,
            g_face_ids,
            g_faces,
            g_flip,
            g_gamma,
            g_gx,
            g_gy,
            g_gz,
            g_h,
            g_head,
            g_lag,
            g_links,
            g_multiplier,
            g_now,
            g_nt,
            g_nx,
            g_ny,
            g_nz,
            g_prev,
            g_radius,
            g_render,
            g_seed,
            g_sparse,
            g_stats,
            g_tri,
            g_v,
            g_x,
            active_exchange,
            stats_flag,
            impulse_add,
            i,
        ),
    )
    g_active.store(active_exchange.load((0 + cell, i)), g_nx * g_ny * g_nz + i)


@common_kernel
@cute.jit
def shift(
    g_active: GMemReadWrite[I32],
    g_balanced: Int32,
    g_bx: Float32,
    g_by: Float32,
    g_bz: Float32,
    g_cache: Int32,
    g_dp: Float32,
    g_dt: Float32,
    g_face_ids: GMemRead[I32],
    g_faces: GMemRead[F32],
    g_flip: Float32,
    g_gamma: Float32,
    g_gx: Float32,
    g_gy: Float32,
    g_gz: Float32,
    g_h: Float32,
    g_head: GMemRead[I32],
    g_lag: GMemReadWrite[F32],
    g_links: GMemRead[I32],
    g_multiplier: GMemReadWrite[F32],
    g_now: GMemRead[F32],
    g_nt: Int32,
    g_nx: Int32,
    g_ny: Int32,
    g_nz: Int32,
    g_prev: GMemRead[F32],
    g_radius: Float32,
    g_render: GMemReadWrite[F32],
    g_seed: Int32,
    g_sparse: Int32,
    g_stats: GMemReadWrite[I32],
    g_tri: GMemRead[I32],
    g_v: GMemReadWrite[F32],
    g_x: GMemReadWrite[F32],
    active_exchange: GMemRead[I32],
    stats_flag: GMemWrite[I32],
    impulse_add: GMemWrite[F32],
    i: int | Integer,
    solve: Constexpr[bool],
) -> None:
    base = cutlass.Float32(1.0 / (1 + 6 * 0.75**3 + 12 * 0.125 + 8 * 0.015625))
    x, delta = (
        _synced(
            g_active,
            g_balanced,
            g_bx,
            g_by,
            g_bz,
            g_cache,
            g_dp,
            g_dt,
            g_face_ids,
            g_faces,
            g_flip,
            g_gamma,
            g_gx,
            g_gy,
            g_gz,
            g_h,
            g_head,
            g_lag,
            g_links,
            g_multiplier,
            g_now,
            g_nt,
            g_nx,
            g_ny,
            g_nz,
            g_prev,
            g_radius,
            g_render,
            g_seed,
            g_sparse,
            g_stats,
            g_tri,
            g_v,
            g_x,
            active_exchange,
            stats_flag,
            impulse_add,
            i,
        ),
        vec(0, 0, 0),
    )
    origin = at3(g_nx, g_ny, g_nz, g_h, x)
    reach = 2 if g_balanced != 0 and 2.0 * g_dp > g_h else 1
    density, den, inv = (base, cutlass.Float32(0), 1.0 / (4.0 * g_dp * g_dp))
    for z in cutlass.range(-reach, reach + 1):
        for y in cutlass.range(-reach, reach + 1):
            for a in cutlass.range(-reach, reach + 1):
                cell = origin + index3(g_nx, g_ny, a, y, z)
                if (
                    cell >= 0
                    and cell < g_nx * g_ny * g_nz
                    and (abs(cell % g_nx - origin % g_nx) <= reach)
                    and (abs(cell // g_nx % g_ny - origin // g_nx % g_ny) <= reach)
                ):
                    j = g_active.load(cell)
                    while j >= 0:
                        if j != i:
                            d = x - _synced(
                                g_active,
                                g_balanced,
                                g_bx,
                                g_by,
                                g_bz,
                                g_cache,
                                g_dp,
                                g_dt,
                                g_face_ids,
                                g_faces,
                                g_flip,
                                g_gamma,
                                g_gx,
                                g_gy,
                                g_gz,
                                g_h,
                                g_head,
                                g_lag,
                                g_links,
                                g_multiplier,
                                g_now,
                                g_nt,
                                g_nx,
                                g_ny,
                                g_nz,
                                g_prev,
                                g_radius,
                                g_render,
                                g_seed,
                                g_sparse,
                                g_stats,
                                g_tri,
                                g_v,
                                g_x,
                                active_exchange,
                                stats_flag,
                                impulse_add,
                                j,
                            )
                            length = dot(d, d)
                            if g_balanced == 0:
                                if (
                                    length < g_dp * g_dp
                                    and length > 1e-18
                                    and (
                                        abs(g_lag.load(i) - g_lag.load(j))
                                        <= 1e-06 * g_dt
                                    )
                                ):
                                    delta = delta + d * (
                                        0.3 * (g_dp * cute.math.rsqrt(length) - 1.0)
                                    )
                            else:
                                w = 1.0 - length * inv
                                if w > 0:
                                    grad = d * (-6.0 * base * w * w * inv)
                                    if cutlass.const_expr(solve):
                                        density += base * w * w * w
                                        den += dot(grad, grad)
                                        delta = delta + grad
                                    else:
                                        delta = delta + grad * (
                                            g_multiplier.load(i) + g_multiplier.load(j)
                                        )
                        j = g_active.load(g_nx * g_ny * g_nz + j)
    if cutlass.const_expr(solve):
        g_multiplier.store(
            -max(0.0, density - 1.0) / max(den + dot(delta, delta), 1e-06 * inv), i
        )
    else:
        write_rw3(g_render, i, delta * min(1.0, 0.22 * g_dp / max(norm(delta), 1e-10)))


@common_kernel
@cute.jit
def move_samples(
    g_active: GMemReadWrite[I32],
    g_balanced: Int32,
    g_bx: Float32,
    g_by: Float32,
    g_bz: Float32,
    g_cache: Int32,
    g_dp: Float32,
    g_dt: Float32,
    g_face_ids: GMemRead[I32],
    g_faces: GMemRead[F32],
    g_flip: Float32,
    g_gamma: Float32,
    g_gx: Float32,
    g_gy: Float32,
    g_gz: Float32,
    g_h: Float32,
    g_head: GMemRead[I32],
    g_lag: GMemReadWrite[F32],
    g_links: GMemRead[I32],
    g_multiplier: GMemReadWrite[F32],
    g_now: GMemRead[F32],
    g_nt: Int32,
    g_nx: Int32,
    g_ny: Int32,
    g_nz: Int32,
    g_prev: GMemRead[F32],
    g_radius: Float32,
    g_render: GMemReadWrite[F32],
    g_seed: Int32,
    g_sparse: Int32,
    g_stats: GMemReadWrite[I32],
    g_tri: GMemRead[I32],
    g_v: GMemReadWrite[F32],
    g_x: GMemReadWrite[F32],
    active_exchange: GMemRead[I32],
    stats_flag: GMemWrite[I32],
    impulse_add: GMemWrite[F32],
    i: int | Integer,
) -> None:
    x, v = (read_rw3(g_x, i), read_rw3(g_v, i))
    end, _ = constrain(
        g_active,
        g_balanced,
        g_bx,
        g_by,
        g_bz,
        g_cache,
        g_dp,
        g_dt,
        g_face_ids,
        g_faces,
        g_flip,
        g_gamma,
        g_gx,
        g_gy,
        g_gz,
        g_h,
        g_head,
        g_lag,
        g_links,
        g_multiplier,
        g_now,
        g_nt,
        g_nx,
        g_ny,
        g_nz,
        g_prev,
        g_radius,
        g_render,
        g_seed,
        g_sparse,
        g_stats,
        g_tri,
        g_v,
        g_x,
        active_exchange,
        stats_flag,
        impulse_add,
        x,
        x + read_rw3(g_render, i),
        v,
        1.0,
        1.0,
        False,
    )
    write_rw3(g_x, i, end)


@common_kernel
@cute.jit
def export_samples(
    g_active: GMemReadWrite[I32],
    g_balanced: Int32,
    g_bx: Float32,
    g_by: Float32,
    g_bz: Float32,
    g_cache: Int32,
    g_dp: Float32,
    g_dt: Float32,
    g_face_ids: GMemRead[I32],
    g_faces: GMemRead[F32],
    g_flip: Float32,
    g_gamma: Float32,
    g_gx: Float32,
    g_gy: Float32,
    g_gz: Float32,
    g_h: Float32,
    g_head: GMemRead[I32],
    g_lag: GMemReadWrite[F32],
    g_links: GMemRead[I32],
    g_multiplier: GMemReadWrite[F32],
    g_now: GMemRead[F32],
    g_nt: Int32,
    g_nx: Int32,
    g_ny: Int32,
    g_nz: Int32,
    g_prev: GMemRead[F32],
    g_radius: Float32,
    g_render: GMemReadWrite[F32],
    g_seed: Int32,
    g_sparse: Int32,
    g_stats: GMemReadWrite[I32],
    g_tri: GMemRead[I32],
    g_v: GMemReadWrite[F32],
    g_x: GMemReadWrite[F32],
    active_exchange: GMemRead[I32],
    stats_flag: GMemWrite[I32],
    impulse_add: GMemWrite[F32],
    i: int | Integer,
) -> None:
    x, v = (read_rw3(g_x, i), read_rw3(g_v, i))
    left = abs(g_lag.load(i))
    sign = -1.0 if g_lag.load(i) < 0 else 1.0
    k = cutlass.Int32(0)
    while k < 128 and left > 1e-09:
        u = (
            _velocity(
                g_active,
                g_balanced,
                g_bx,
                g_by,
                g_bz,
                g_cache,
                g_dp,
                g_dt,
                g_face_ids,
                g_faces,
                g_flip,
                g_gamma,
                g_gx,
                g_gy,
                g_gz,
                g_h,
                g_head,
                g_lag,
                g_links,
                g_multiplier,
                g_now,
                g_nt,
                g_nx,
                g_ny,
                g_nz,
                g_prev,
                g_radius,
                g_render,
                g_seed,
                g_sparse,
                g_stats,
                g_tri,
                g_v,
                g_x,
                active_exchange,
                stats_flag,
                impulse_add,
                x,
                v,
            )
            * sign
        )
        step = min(left, 0.45 * g_h / max(norm(u), 1e-08))
        x, _ = constrain(
            g_active,
            g_balanced,
            g_bx,
            g_by,
            g_bz,
            g_cache,
            g_dp,
            g_dt,
            g_face_ids,
            g_faces,
            g_flip,
            g_gamma,
            g_gx,
            g_gy,
            g_gz,
            g_h,
            g_head,
            g_lag,
            g_links,
            g_multiplier,
            g_now,
            g_nt,
            g_nx,
            g_ny,
            g_nz,
            g_prev,
            g_radius,
            g_render,
            g_seed,
            g_sparse,
            g_stats,
            g_tri,
            g_v,
            g_x,
            active_exchange,
            stats_flag,
            impulse_add,
            x,
            x + u * step,
            v,
            1.0,
            1.0,
            False,
        )
        left -= step
        k += 1
    write_rw3(g_render, i, x)


@aot_kernel("solver_stflip_transport_particles")
@variants(
    ParticleSpec("bin_water"),
    ParticleSpec("advect"),
    ParticleSpec("solve"),
    ParticleSpec("shift"),
    ParticleSpec("move_samples"),
    ParticleSpec("export_samples"),
)
class ParticleKernel(CuteKernel[ParticleSpec]):
    @classmethod
    def default_spec(cls) -> ParticleSpec:
        return ParticleSpec("advect")

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name=self.spec.stage,
            tensors=(
                SymbolicTensorSpec("x", "float32", (SymDim("x0"),), 4, "readwrite"),
                SymbolicTensorSpec("v", "float32", (SymDim("v0"),), 4, "readwrite"),
                SymbolicTensorSpec(
                    "render", "float32", (SymDim("render0"),), 4, "readwrite"
                ),
                SymbolicTensorSpec("lag", "float32", (SymDim("lag0"),), 4, "readwrite"),
                SymbolicTensorSpec("prev", "float32", (SymDim("prev0"),), 4, "read"),
                SymbolicTensorSpec("now", "float32", (SymDim("now0"),), 4, "read"),
                SymbolicTensorSpec(
                    "impulse", "float32", (SymDim("impulse0"),), 4, "readwrite"
                ),
                SymbolicTensorSpec("tri", "int32", (SymDim("tri0"),), 4, "read"),
                SymbolicTensorSpec("faces", "float32", (SymDim("faces0"),), 4, "read"),
                SymbolicTensorSpec(
                    "face_ids", "int32", (SymDim("face_ids0"),), 4, "read"
                ),
                SymbolicTensorSpec("cells", "float32", (SymDim("cells0"),), 4, "read"),
                SymbolicTensorSpec(
                    "stats", "int32", (SymDim("stats0"),), 4, "readwrite"
                ),
                SymbolicTensorSpec("sums", "float32", (SymDim("sums0"),), 4, "read"),
                SymbolicTensorSpec(
                    "active", "int32", (SymDim("active0"),), 4, "readwrite"
                ),
                SymbolicTensorSpec("head", "int32", (SymDim("head0"),), 4, "read"),
                SymbolicTensorSpec("links", "int32", (SymDim("links0"),), 4, "read"),
                SymbolicTensorSpec("air", "float32", (SymDim("air0"),), 4, "read"),
                SymbolicTensorSpec("tmp", "float32", (SymDim("tmp0"),), 4, "read"),
                SymbolicTensorSpec(
                    "normal", "float32", (SymDim("normal0"),), 4, "read"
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
                SymbolicTensorSpec("warm", "float32", (SymDim("warm0"),), 4, "read"),
                SymbolicTensorSpec(
                    "cached", "float32", (SymDim("cached0"),), 4, "read"
                ),
                SymbolicTensorSpec("dirty", "int32", (SymDim("dirty0"),), 4, "read"),
                SymbolicTensorSpec("order", "int32", (SymDim("order0"),), 4, "read"),
                SymbolicTensorSpec(
                    "multiplier", "float32", (SymDim("multiplier0"),), 4, "readwrite"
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
        stats: Addressable,
        sums: CuteTensorLike,
        active: Addressable,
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
        x_view: GMemReadWrite[F32] = GMemReadWrite(x, alignment_bytes=4)
        v_view: GMemReadWrite[F32] = GMemReadWrite(v, alignment_bytes=4)
        render_view: GMemReadWrite[F32] = GMemReadWrite(render, alignment_bytes=4)
        lag_view: GMemReadWrite[F32] = GMemReadWrite(lag, alignment_bytes=4)
        prev_view: GMemRead[F32] = GMemRead(prev, alignment_bytes=4)
        now_view: GMemRead[F32] = GMemRead(now, alignment_bytes=4)
        impulse_view: GMemReadWrite[F32] = GMemReadWrite(impulse, alignment_bytes=4)
        tri_view: GMemRead[I32] = GMemRead(tri, alignment_bytes=4)
        faces_view: GMemRead[F32] = GMemRead(faces, alignment_bytes=4)
        face_ids_view: GMemRead[I32] = GMemRead(face_ids, alignment_bytes=4)
        cells_view: GMemRead[F32] = GMemRead(cells, alignment_bytes=4)
        stats_view: GMemReadWrite[I32] = GMemReadWrite(stats, alignment_bytes=4)
        sums_view: GMemRead[F32] = GMemRead(sums, alignment_bytes=4)
        active_view: GMemReadWrite[I32] = GMemReadWrite(active, alignment_bytes=4)
        head_view: GMemRead[I32] = GMemRead(head, alignment_bytes=4)
        links_view: GMemRead[I32] = GMemRead(links, alignment_bytes=4)
        air_view: GMemRead[F32] = GMemRead(air, alignment_bytes=4)
        tmp_view: GMemRead[F32] = GMemRead(tmp, alignment_bytes=4)
        normal_view: GMemRead[F32] = GMemRead(normal, alignment_bytes=4)
        color_view: GMemRead[F32] = GMemRead(color, alignment_bytes=4)
        curvature_view: GMemRead[F32] = GMemRead(curvature, alignment_bytes=4)
        tiles_view: GMemRead[I32] = GMemRead(tiles, alignment_bytes=4)
        ledger_view: GMemRead[F32] = GMemRead(ledger, alignment_bytes=4)
        moments_view: GMemRead[F32] = GMemRead(moments, alignment_bytes=4)
        field_view: GMemRead[F32] = GMemRead(field, alignment_bytes=4)
        warm_view: GMemRead[F32] = GMemRead(warm, alignment_bytes=4)
        cached_view: GMemRead[F32] = GMemRead(cached, alignment_bytes=4)
        dirty_view: GMemRead[I32] = GMemRead(dirty, alignment_bytes=4)
        order_view: GMemRead[I32] = GMemRead(order, alignment_bytes=4)
        multiplier_view: GMemReadWrite[F32] = GMemReadWrite(
            multiplier, alignment_bytes=4
        )
        status_view: GMemRead[I32] = GMemRead(status, alignment_bytes=4)
        active_component = Exchange(self.spec, active.iterator)
        stats_component = AtomicFlags(self.spec, stats.iterator)
        impulse_component = FloatAdd(self.spec, impulse.iterator)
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
            active_component,
            stats_component,
            impulse_component,
        ).launch(grid=(workers, 1, 1), block=(128, 1, 1), stream=stream)

    @cute.kernel
    def kernel(
        self,
        x: GMemReadWrite[F32],
        v: GMemReadWrite[F32],
        render: GMemReadWrite[F32],
        lag: GMemReadWrite[F32],
        prev: GMemRead[F32],
        now: GMemRead[F32],
        impulse: GMemReadWrite[F32],
        tri: GMemRead[I32],
        faces: GMemRead[F32],
        face_ids: GMemRead[I32],
        cells: GMemRead[F32],
        stats: GMemReadWrite[I32],
        sums: GMemRead[F32],
        active: GMemReadWrite[I32],
        head: GMemRead[I32],
        links: GMemRead[I32],
        air: GMemRead[F32],
        tmp: GMemRead[F32],
        normal: GMemRead[F32],
        color: GMemRead[F32],
        curvature: GMemRead[F32],
        tiles: GMemRead[I32],
        ledger: GMemRead[F32],
        moments: GMemRead[F32],
        field: GMemRead[F32],
        warm: GMemRead[F32],
        cached: GMemRead[F32],
        dirty: GMemRead[I32],
        order: GMemRead[I32],
        multiplier: GMemReadWrite[F32],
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
        active_component: Exchange,
        stats_component: AtomicFlags[ParticleSpec],
        impulse_component: FloatAdd,
    ) -> None:
        active_exchange: GMemRead[I32] = GMemRead(active_component, alignment_bytes=4)
        stats_flag: GMemWrite[I32] = GMemWrite(stats_component, alignment_bytes=4)
        impulse_add: GMemWrite[F32] = GMemWrite(impulse_component, alignment_bytes=4)
        op = cutlass.const_expr(self.spec.stage)
        lane, block = cute.arch.thread_idx()[0], cute.arch.block_idx()[0]
        tid, threads = block * 128 + lane, workers * 128
        for particle in cutlass.range(tid, n, threads):
            if cutlass.const_expr(op == "bin_water"):
                bin_water(
                    active,
                    balanced,
                    bx,
                    by,
                    bz,
                    cache,
                    dp,
                    dt,
                    face_ids,
                    faces,
                    flip,
                    gamma,
                    gx,
                    gy,
                    gz,
                    h,
                    head,
                    lag,
                    links,
                    multiplier,
                    now,
                    nt,
                    nx,
                    ny,
                    nz,
                    prev,
                    radius,
                    render,
                    seed,
                    sparse,
                    stats,
                    tri,
                    v,
                    x,
                    active_exchange,
                    stats_flag,
                    impulse_add,
                    particle,
                )
            else:
                i = order.load(1024 + particle) if sorted_ids != 0 else particle
                if cutlass.const_expr(op == "advect"):
                    advect(
                        active,
                        balanced,
                        bx,
                        by,
                        bz,
                        cache,
                        dp,
                        dt,
                        face_ids,
                        faces,
                        flip,
                        gamma,
                        gx,
                        gy,
                        gz,
                        h,
                        head,
                        lag,
                        links,
                        multiplier,
                        now,
                        nt,
                        nx,
                        ny,
                        nz,
                        prev,
                        radius,
                        render,
                        seed,
                        sparse,
                        stats,
                        tri,
                        v,
                        x,
                        active_exchange,
                        stats_flag,
                        impulse_add,
                        i,
                    )
                elif cutlass.const_expr(op == "solve"):
                    shift(
                        active,
                        balanced,
                        bx,
                        by,
                        bz,
                        cache,
                        dp,
                        dt,
                        face_ids,
                        faces,
                        flip,
                        gamma,
                        gx,
                        gy,
                        gz,
                        h,
                        head,
                        lag,
                        links,
                        multiplier,
                        now,
                        nt,
                        nx,
                        ny,
                        nz,
                        prev,
                        radius,
                        render,
                        seed,
                        sparse,
                        stats,
                        tri,
                        v,
                        x,
                        active_exchange,
                        stats_flag,
                        impulse_add,
                        i,
                        True,
                    )
                elif cutlass.const_expr(op == "shift"):
                    shift(
                        active,
                        balanced,
                        bx,
                        by,
                        bz,
                        cache,
                        dp,
                        dt,
                        face_ids,
                        faces,
                        flip,
                        gamma,
                        gx,
                        gy,
                        gz,
                        h,
                        head,
                        lag,
                        links,
                        multiplier,
                        now,
                        nt,
                        nx,
                        ny,
                        nz,
                        prev,
                        radius,
                        render,
                        seed,
                        sparse,
                        stats,
                        tri,
                        v,
                        x,
                        active_exchange,
                        stats_flag,
                        impulse_add,
                        i,
                        False,
                    )
                elif cutlass.const_expr(op == "move_samples"):
                    move_samples(
                        active,
                        balanced,
                        bx,
                        by,
                        bz,
                        cache,
                        dp,
                        dt,
                        face_ids,
                        faces,
                        flip,
                        gamma,
                        gx,
                        gy,
                        gz,
                        h,
                        head,
                        lag,
                        links,
                        multiplier,
                        now,
                        nt,
                        nx,
                        ny,
                        nz,
                        prev,
                        radius,
                        render,
                        seed,
                        sparse,
                        stats,
                        tri,
                        v,
                        x,
                        active_exchange,
                        stats_flag,
                        impulse_add,
                        i,
                    )
                else:
                    export_samples(
                        active,
                        balanced,
                        bx,
                        by,
                        bz,
                        cache,
                        dp,
                        dt,
                        face_ids,
                        faces,
                        flip,
                        gamma,
                        gx,
                        gy,
                        gz,
                        h,
                        head,
                        lag,
                        links,
                        multiplier,
                        now,
                        nt,
                        nx,
                        ny,
                        nz,
                        prev,
                        radius,
                        render,
                        seed,
                        sparse,
                        stats,
                        tri,
                        v,
                        x,
                        active_exchange,
                        stats_flag,
                        impulse_add,
                        i,
                    )
