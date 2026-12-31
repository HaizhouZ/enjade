"""Interpolation and reduced section distance for MPM fields."""

from cutlass.cute import Float32, Int32, Integer
from kCuteDSL.core import GMemRead, common_kernel
from kCuteDSL.dsl import cute, cutlass
from kCuteDSL.types import F32, I32, CuteTensorLike

from enjade.backend.math.common import dot
from enjade.backend.math.spec import LocalTensor
from enjade.backend.views.common import local_arrays
from enjade.core.operators.mpm_stencil.common import cell_node, offset3, shape


@common_kernel
@cute.jit
def interpolate_boundary(
    fields: Int32,
    n: Int32,
    h: Float32,
    base: int | Integer,
    r: CuteTensorLike,
    layer: Int32,
    info: LocalTensor,
    result: LocalTensor,
    mapping: GMemRead[I32],
    centers: GMemRead[F32],
    section: GMemRead[F32],
    section_count: Int32,
) -> tuple[Float32, Float32]:
    mass, fill = cutlass.Float32(0), cutlass.Float32(0)
    info.fill(0.0)
    result.fill(0.0)
    for c in cutlass.range(8):
        cell = base + offset3(c, n - 1)
        if fields > 1:
            cell = mapping.load(layer + cell_node(cell, n))
        if cell >= 0:
            w = shape(r, c)
            mass += w * centers.load(23 * cell)
            if section_count > 0:
                for k in cutlass.range_constexpr(8):
                    info[k] += w * section.load(8 * cell + k)
            volume = centers.load(23 * cell + 21) / (h * h * h)
            fill += w * volume
            for k in cutlass.range_constexpr(3):
                result[k] += (
                    volume
                    * (w + shape(r, c ^ (4 >> k)))
                    * (1.0 if (c & (4 >> k)) == 0 else -1.0)
                )
    return cutlass.Float32(mass), cutlass.Float32(fill)


@common_kernel
@cute.jit
def section_distance(
    q: CuteTensorLike,
    info: CuteTensorLike,
    mass: Float32,
    h: Float32,
    normal: LocalTensor,
) -> Float32:
    d, axis = local_arrays(2)
    for k in cutlass.range_constexpr(3):
        d[k] = q[k] - info[k] / mass
        axis[k] = info[3 + k] / mass
    length2 = dot(axis, axis)
    gap = cutlass.Float32(2.0) * h
    normal.fill(0.0)
    if length2 > 1.0e-12:
        radius = info[6] / mass
        along = dot(d, axis) / length2
        for k in cutlass.range_constexpr(3):
            axial = along * axis[k]
            normal[k] = d[k] - axial if radius < 0.0 else axial
        dist = cute.math.sqrt(dot(normal, normal))
        if dot(d, d) - dist * dist <= h * h:
            gap = dist - abs(radius)
        for k in cutlass.range_constexpr(3):
            normal[k] /= max(dist, 1.0e-20)
    return cutlass.Float32(gap)
