"""Plane and mesh bounds on interpolation stencils."""

from typing import Protocol, runtime_checkable

from cutlass.cute import Float, Float32, Int32, Integer
from kCuteDSL.core import GMemRead, GMemWrite, common_kernel
from kCuteDSL.dsl import cute, cutlass
from kCuteDSL.types import F32, I32, U32, CuteTensorLike

from enjade.backend.views.common import local_arrays
from enjade.core.fields.spec import Field
from enjade.core.operators.mpm_stencil.common import div_down


@runtime_checkable
class DeltaRead(Protocol):
    def load(self, coord: int | Integer, /) -> float | Float: ...


@cute.extern(name="__nv_fmaf_rd", overloaded=False)
def fma_down(x: Float32, y: Float32, z: Float32) -> Float32: ...


@common_kernel
@cute.jit
def support(
    i: Int32,
    normal: CuteTensorLike,
    direction: Float32,
    bound: Float32,
    mapped: GMemRead[I32],
    weights: GMemRead[F32],
    delta: DeltaRead,
    minimum: GMemWrite[U32],
) -> Float32:
    closing = cutlass.Float32(0)
    for j in cutlass.range_constexpr(4):
        k = 4 * i + j
        idx = mapped.load(k)
        if idx >= 0:
            c = (
                direction
                * weights.load(k)
                * (
                    normal[0] * delta.load(3 * idx)
                    + normal[1] * delta.load(3 * idx + 1)
                    + normal[2] * delta.load(3 * idx + 2)
                )
            )
            if c > 0.0:
                closing += c
                if bound < 1.0:
                    minimum.store(cutlass.Float32(bound).bitcast(cutlass.Uint32), idx)
    return closing


@common_kernel
@cute.jit
def limit(gap: Float32, closing: Float32, gamma: Float32) -> Float32:
    bound = cutlass.Float32(1)
    if closing > 0.0 and gap < closing:
        f = cutlass.Float32(div_down(max(gap, 0.0), closing))
        bound = max(0.0, min(f * gamma, f - 1e-3))
    return cutlass.Float32(bound)


@common_kernel
@cute.jit
def plane_bound(
    i: Int32,
    cap: Int32,
    planes: Int32,
    stride: Int32,
    gamma: Float32,
    mapped: GMemRead[I32],
    ints: GMemRead[I32],
    weights: GMemRead[F32],
    plane: GMemRead[F32],
    scalars: GMemRead[F32],
    q: GMemRead[F32],
    delta: DeltaRead,
    minimum: GMemWrite[U32],
) -> None:
    for j in cutlass.range(planes):
        (normal,) = local_arrays(1)
        for k in cutlass.range_constexpr(3):
            normal[k] = plane.load(j * stride + k)
        radius = scalars.load(ints.load(Field.collision_thickness) + cap + i)
        gap = -plane.load(j * stride + 7) - radius
        for k in cutlass.range_constexpr(3):
            gap = cutlass.Float32(fma_down(normal[k], q.load(3 * (cap + i) + k), gap))
        if gap < 0.0:
            for k in cutlass.range_constexpr(4):
                node = mapped.load(4 * i + k)
                if node >= 0:
                    minimum.store(cutlass.Uint32(0), node)
        else:
            b = limit(
                gap,
                support(
                    i,
                    normal,
                    cutlass.Float32(-1.0),
                    cutlass.Float32(1.0),
                    mapped,
                    weights,
                    delta,
                    minimum,
                ),
                gamma,
            )
            if b < 1.0:
                support(
                    i, normal, cutlass.Float32(-1.0), b, mapped, weights, delta, minimum
                )


@common_kernel
@cute.jit
def mesh_bound(
    idx: Int32,
    cap: Int32,
    surface: Int32,
    normal_stride: Int32,
    gamma: Float32,
    mapped: GMemRead[I32],
    ints: GMemRead[I32],
    weights: GMemRead[F32],
    normals: GMemRead[F32],
    coeff: GMemRead[F32],
    delta: DeltaRead,
    minimum: GMemWrite[U32],
) -> None:
    pair = ints.load(Field.dat_candidates) + 5 * idx
    edge = ints.load(pair) != 0
    (normal,) = local_arrays(1)
    for k in cutlass.range_constexpr(3):
        normal[k] = normals.load(normal_stride * idx + k)
    for h in cutlass.range(4 if edge else 3):
        left = h // 2 if edge else 0
        right = 2 + h % 2 if edge else 1 + h
        p = ints.load(pair + 1 + left) - cap
        q = ints.load(pair + 1 + right) - cap
        lp, rq = p >= 0 and p < surface, q >= 0 and q < surface
        if lp or rq:
            cl = max(0.0, -coeff.load(8 * idx + 4 + left))
            cr = max(0.0, -coeff.load(8 * idx + 4 + right))
            if lp:
                cl = support(
                    p,
                    normal,
                    cutlass.Float32(-1.0),
                    cutlass.Float32(1.0),
                    mapped,
                    weights,
                    delta,
                    minimum,
                )
            if rq:
                cr = support(
                    q,
                    normal,
                    cutlass.Float32(1.0),
                    cutlass.Float32(1.0),
                    mapped,
                    weights,
                    delta,
                    minimum,
                )
            b = limit(coeff.load(8 * idx + h), cutlass.Float32(cl + cr), gamma)
            if b < 1.0:
                if lp:
                    support(
                        p,
                        normal,
                        cutlass.Float32(-1.0),
                        b,
                        mapped,
                        weights,
                        delta,
                        minimum,
                    )
                if rq:
                    support(
                        q,
                        normal,
                        cutlass.Float32(1.0),
                        b,
                        mapped,
                        weights,
                        delta,
                        minimum,
                    )
