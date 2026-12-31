"""Signed deformation repair and constitutive return."""

from cutlass.cute import Boolean, Float
from kCuteDSL.core import GMemRead, common_kernel
from kCuteDSL.dsl import cute, cutlass
from kCuteDSL.types import F32, CuteTensorLike

from enjade.backend.math.common import cross, dot, jacobi_columns
from enjade.backend.math.spec import LocalTensor
from enjade.backend.views.common import local_arrays


@common_kernel
@cute.jit
def norm2(f: LocalTensor) -> float | Float:
    return (
        dot(f[0, None], f[0, None])
        + dot(f[1, None], f[1, None])
        + dot(f[2, None], f[2, None])
    )


@common_kernel
@cute.jit
def reconstruct(f: LocalTensor, v: CuteTensorLike, out: LocalTensor) -> None:
    for i in cutlass.range_constexpr(3):
        for j in cutlass.range_constexpr(3):
            out[i, j] = dot(f[i, None], v[j, None])


@common_kernel
@cute.jit
def recover(
    f: LocalTensor, out: LocalTensor, mu: float | Float, bulk: float | Float
) -> None:
    (v,) = local_arrays(1, (3, 3))
    s, normal, axis = local_arrays(3)
    jacobi_columns(f, v, s)
    i = cutlass.Int32(1) if s[1] > s[0] else cutlass.Int32(0)
    if s[2] > s[i]:
        i = 2
    if s[i] < 0.0001:
        out.fill(0.0)
        for b in cutlass.range_constexpr(3):
            out[b, b] = 1.0
    else:
        j, k = ((i + 1) % 3, (i + 2) % 3)
        inv = 1.0 / s[i]
        for b in cutlass.range_constexpr(3):
            f[b, i] *= inv
        if s[j] < s[k]:
            j, k = (k, j)
        parity = 1.0 if j == (i + 1) % 3 else -1.0
        cross(f[None, i], f[None, j], normal)
        if dot(normal, normal) < 1e-14:
            s[j] = 1.0
            axis.fill(0.0)
            if abs(f[0, i]) > 0.8:
                axis[1] = 1.0
            else:
                axis[0] = 1.0
            cross(f[None, i], axis, normal)
        scale = parity * cute.math.rsqrt(dot(normal, normal))
        for b in cutlass.range_constexpr(3):
            f[b, k] = normal[b] * scale
        cross(f[None, k], f[None, i], axis)
        for b in cutlass.range_constexpr(3):
            f[b, j] = axis[b] * parity
        if s[i] * s[j] < 0.0001:
            s[j] = 1.0
        area = s[i] * s[j]
        s[k] = (bulk + mu) * area / (mu + bulk * area * area)
        for col in cutlass.range_constexpr(3):
            for b in cutlass.range_constexpr(3):
                f[b, col] *= s[col]
        reconstruct(f, v, out)


@common_kernel
@cute.jit
def deviator(d: CuteTensorLike) -> float | Float:
    mean = (d[0] + d[1] + d[2]) / 3.0
    for k in cutlass.range_constexpr(3):
        d[k] -= mean
    return mean


@common_kernel
@cute.jit
def project(
    f: LocalTensor,
    out: LocalTensor,
    jac: float | Float,
    param: GMemRead[F32],
    jp: float | Float,
    accumulated: float | Float,
    limit: float | Float,
    tension: float | Float,
    slope: float | Float,
    hardening: float | Float,
    tensile: float | Float,
    dilation: float | Float,
    cap: float | Float,
) -> tuple[bool | Boolean, float | Float, float | Float]:
    mu, bulk, alpha = (param.load(0), param.load(1) + param.load(0), param.load(2))
    pressure = jac * (bulk * (jac - 1.0) - mu)
    changed = cutlass.Boolean(False)
    increment = cutlass.Float32(0)
    elastic = cutlass.Boolean(False)
    if limit == 0.0 and jac < 1.0 and (cap == 0.0 or jac >= 1.0 - cap):
        (gram,) = local_arrays(1, (3, 3))
        for i in cutlass.range_constexpr(3):
            for j in cutlass.range_constexpr(3):
                gram[i, j] = dot(f[i, None], f[j, None])
        avg = (gram[0, 0] + gram[1, 1] + gram[2, 2]) / 3.0
        for i in cutlass.range_constexpr(3):
            gram[i, i] -= avg
        elastic = (
            mu * cute.math.sqrt(norm2(gram)) + 3.0 * alpha * (mu * avg + pressure)
            <= 0.0
        )
    if not elastic:
        (v,) = local_arrays(1, (3, 3))
        s, d, squared = local_arrays(3)
        jacobi_columns(f, v, s)
        mean = cute.math.log(jac) / 3.0
        for i in cutlass.range_constexpr(3):
            d[i] = cute.math.log(s[i]) - mean
        if limit != 0.0:
            deviator(d)
            norm = cute.math.sqrt(dot(d, d))
            if limit < 0.0:
                strength = (
                    -limit + slope * max(0.0, -3.0 * mean) + hardening * accumulated
                )
                increment = max(0.0, (norm - strength) / (1.0 + hardening))
            volume = cutlass.Float32(1)
            for i in cutlass.range_constexpr(3):
                adjusted = s[i]
                if limit > 0.0:
                    adjusted = min(1.0 + tension, max(1.0 - limit, s[i]))
                else:
                    if increment > 0.0:
                        adjusted = cute.math.exp(mean + d[i] * (1.0 - increment / norm))
                    if tensile != 0.0:
                        adjusted = min(adjusted, cute.math.exp(tensile))
                changed = changed or adjusted != s[i]
                for b in cutlass.range_constexpr(3):
                    f[b, i] *= adjusted / s[i]
                volume *= adjusted
            if limit > 0.0 or tensile != 0.0:
                jp = jp * jac / volume
        else:
            trial = mean
            if cap != 0.0 and jac < 1.0 - cap:
                mean = cute.math.log(1.0 - cap) / 3.0
                pressure = (1.0 - cap) * (-bulk * cap - mu)
            apex = jac >= 1.0 or mu * cute.math.exp(2.0 * mean) + pressure >= 0.0
            lo, hi = (cutlass.Float32(0), cutlass.Float32(1))
            if not apex:
                deviator(d)
                for _ in cutlass.range(24):
                    a = 0.5 * (lo + hi)
                    cm = mean - dilation * (1.0 - a) * cute.math.sqrt(dot(d, d)) / 3.0
                    cj = cute.math.exp(3.0 * cm)
                    if cap != 0.0 and cj < 1.0 - cap:
                        cj = 1.0 - cap
                        cm = cute.math.log(cj) / 3.0
                    cp = cj * (bulk * (cj - 1.0) - mu) if dilation != 0.0 else pressure
                    for k in cutlass.range_constexpr(3):
                        squared[k] = cute.math.exp(2.0 * (cm + a * d[k]))
                    avg = deviator(squared)
                    if (
                        mu * cute.math.sqrt(dot(squared, squared))
                        + 3.0 * alpha * (mu * avg + cp)
                        <= 0.0
                    ):
                        lo = a
                    else:
                        hi = a
            increment = (1.0 if apex else 1.0 - lo) * cute.math.sqrt(dot(d, d))
            if not apex and dilation > 0.0:
                mean -= dilation * increment / 3.0
            if cap != 0.0:
                mean = max(mean, cute.math.log(1.0 - cap) / 3.0)
            for i in cutlass.range_constexpr(3):
                scale = (1.0 if apex else cute.math.exp(mean + lo * d[i])) / s[i]
                for b in cutlass.range_constexpr(3):
                    f[b, i] *= scale
            jp *= jac if apex else cute.math.exp(3.0 * (trial - mean))
            changed = cutlass.Boolean(True)
        if changed:
            reconstruct(f, v, out)
    return (changed, jp, increment)
