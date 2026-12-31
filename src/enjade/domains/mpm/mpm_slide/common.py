"""Register-local particle coordinates."""

from cutlass.base_dsl.typing import Constexpr
from cutlass.cute import Boolean, Float32, Int32, Integer
from kCuteDSL.core import GMemRead, GMemReadWrite, GMemWrite, common_kernel
from kCuteDSL.dsl import cute, cutlass
from kCuteDSL.types import F32, I32, U32, U64

from enjade.backend.math.common import dot
from enjade.backend.math.spec import LocalTensor
from enjade.backend.views.common import local_arrays
from enjade.core.geometry.response.common import project_recovered_force
from enjade.domains.mpm.mpm_limits.common import limit, support


@common_kernel
@cute.jit
def particle_position(x: GMemRead[F32], p: int | Integer) -> LocalTensor:
    (position,) = local_arrays(1)
    for k in cutlass.range_constexpr(3):
        position[k] = x.load(3 * p + k)
    return position


@common_kernel
@cute.jit
def particle_row(
    g: GMemRead[F32], particle: int | Integer, axis: int | Integer
) -> LocalTensor:
    (row,) = local_arrays(1)
    for k in cutlass.range_constexpr(3):
        row[k] = g.load(9 * particle + 3 * axis + k)
    return row


@common_kernel
@cute.jit
def separate(
    p: Int32,
    q: Int32,
    offsets: GMemRead[I32],
    rest: GMemRead[F32],
    arc: GMemRead[F32],
    h: Float32,
    arc_extent0: Int32,
) -> bool | Boolean:
    separate = offsets.load(p) != offsets.load(q)
    if arc_extent0 > 0:
        separate_active = not separate and arc.load(p) >= -1.0 and (arc.load(q) >= -1.0)
        if separate_active:
            d2 = cutlass.Float32(0.0)
            if arc.load(p) >= 0.0:
                d2 = (arc.load(p) - arc.load(q)) ** 2
            else:
                for k in cutlass.range_constexpr(3):
                    d2 += (rest.load(3 * p + k) - rest.load(3 * q + k)) ** 2
            separate = d2 > 27.0 * h * h
    return separate


@common_kernel
@cute.jit
def sweep(
    i: Int32,
    j: Int32,
    clip: Constexpr[bool],
    n: Int32,
    h: Float32,
    dt: Float32,
    gamma: Float32,
    x: GMemRead[F32],
    motion_field: GMemReadWrite[F32],
    radii: GMemRead[F32],
    mass: GMemRead[F32],
    settings: GMemRead[F32],
    offsets: GMemRead[I32],
    mapped: GMemRead[I32],
    w: GMemRead[F32],
    delta: GMemRead[F32],
    alpha: GMemWrite[U32],
    patches: GMemReadWrite[F32],
    count_atomic: GMemReadWrite[I32],
    status_atomic: GMemWrite[I32],
    degree_atomic: GMemWrite[I32],
    owners_atomic: GMemWrite[U64],
    owners_extent0: Int32,
    mass_extent0: Int32,
    patches_extent0: Int32,
) -> None:
    rel, motion, normal = local_arrays(3)
    for k in cutlass.range_constexpr(3):
        rel[k] = x.load(3 * j + k) - x.load(3 * i + k)
        motion[k] = motion_field.load(3 * j + k) - motion_field.load(3 * i + k)
    radius = radii.load(i) + radii.load(j)
    if cutlass.const_expr(clip):
        for k in cutlass.range_constexpr(3):
            normal[k] = max(
                0.0,
                abs(rel[k])
                - motion_field.load(3 * i + k)
                - motion_field.load(3 * j + k),
            )
            if rel[k] < 0.0:
                normal[k] = -normal[k]
        length = cute.math.sqrt(dot(normal, normal))
        if length < radius:
            anchor = cute.math.sqrt(dot(rel, rel))
            bound = cutlass.Float32(0.0)
            if length > 0.0:
                for k in cutlass.range_constexpr(3):
                    normal[k] /= length
                closing = support(
                    i,
                    normal,
                    cutlass.Float32(1.0),
                    cutlass.Float32(1.0),
                    mapped,
                    w,
                    delta,
                    alpha,
                ) + support(
                    j,
                    normal,
                    cutlass.Float32(-1.0),
                    cutlass.Float32(1.0),
                    mapped,
                    w,
                    delta,
                    alpha,
                )
                bound = limit(
                    cutlass.Float32(dot(rel, normal) - radius),
                    cutlass.Float32(closing),
                    cutlass.Float32(gamma),
                )
            if anchor > 0.0 and bound < 1.0:
                for k in cutlass.range_constexpr(3):
                    rel[k] /= anchor
                closing = support(
                    i,
                    rel,
                    cutlass.Float32(1.0),
                    cutlass.Float32(1.0),
                    mapped,
                    w,
                    delta,
                    alpha,
                ) + support(
                    j,
                    rel,
                    cutlass.Float32(-1.0),
                    cutlass.Float32(1.0),
                    mapped,
                    w,
                    delta,
                    alpha,
                )
                radial = limit(
                    cutlass.Float32(anchor - radius),
                    cutlass.Float32(closing),
                    cutlass.Float32(gamma),
                )
                if radial >= bound:
                    bound = radial
                    for k in cutlass.range_constexpr(3):
                        normal[k] = rel[k]
                if bound < 1.0:
                    support(
                        i,
                        normal,
                        cutlass.Float32(1.0),
                        cutlass.Float32(bound),
                        mapped,
                        w,
                        delta,
                        alpha,
                    )
                    support(
                        j,
                        normal,
                        cutlass.Float32(-1.0),
                        cutlass.Float32(bound),
                        mapped,
                        w,
                        delta,
                        alpha,
                    )
    else:
        g = dot(rel, rel) - radius * radius
        approach = -dot(rel, motion)
        speed2 = dot(motion, motion)
        time = max(0.0, min(1.0, approach / max(speed2, 1e-30)))
        closest = g + time * (time * speed2 - 2.0 * approach)
        disc = approach * approach - speed2 * g
        if g <= 0.0:
            time = 0.0
        elif approach > 0.0 and disc >= 0.0:
            time = min(time, g / (approach + cute.math.sqrt(disc)))
        if closest <= max(h * (radius + 0.25 * h), h * h):
            for k in cutlass.range_constexpr(3):
                normal[k] = rel[k] + time * motion[k]
            dist = cute.math.sqrt(dot(normal, normal))
            if dist > 0.0:
                row = count_atomic.load(cutlass.Int32(1))
                if row >= patches_extent0 // 14:
                    status_atomic.store(cutlass.Int32(8192), 0)
                else:
                    t = 14 * row
                    patches.store(cutlass.Int32(i).bitcast(cutlass.Float32), t)
                    patches.store(cutlass.Int32(j).bitcast(cutlass.Float32), t + 1)
                    gap = max(0.0, dot(rel, normal) / dist - radius)
                    patches.store(gap, t + 2)
                    patches.store(0.0, t + 9)
                    patches.store(0.0, t + 10)
                    for k in cutlass.range_constexpr(3):
                        normal[k] /= dist
                        motion[k] = (-motion[k] - gap * normal[k]) / dt
                    reduced = (
                        mass.load(i) * mass.load(j) / (mass.load(i) + mass.load(j))
                    )
                    if project_recovered_force(normal, settings.load(2), motion) <= 0.0:
                        motion.fill(0.0)
                    else:
                        degree_atomic.store(cutlass.Int32(1), i)
                        degree_atomic.store(cutlass.Int32(1), j)
                    if owners_extent0 > 0 and offsets.load(i) != offsets.load(j):
                        distance = max(0.0, cute.math.sqrt(dot(rel, rel)) - radius)
                        if dot(motion, motion) > 0.0:
                            distance = 0.0
                        score = (
                            cutlass.Uint64(
                                ~cutlass.Float32(distance).bitcast(cutlass.Uint32)
                            )
                            << 32
                        )
                        cells = n * n * n
                        size = mass_extent0
                        owners_atomic.store(
                            score | cutlass.Uint64(~cutlass.Uint32(j)),
                            offsets.load(j) // cells * size + i,
                        )
                        owners_atomic.store(
                            score | cutlass.Uint64(~cutlass.Uint32(i)),
                            offsets.load(i) // cells * size + j,
                        )
                    for k in cutlass.range_constexpr(3):
                        patches.store(normal[k], t + 3 + k)
                        patches.store(reduced / dt * motion[k], t + 6 + k)
