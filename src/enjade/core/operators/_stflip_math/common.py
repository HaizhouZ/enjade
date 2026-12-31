"""Three-component arithmetic shared by the ST-FLIP device stages."""

from cutlass.base_dsl.typing import Constexpr
from cutlass.cute import Boolean, Float, Integer, Numeric, TensorSSA
from kCuteDSL.core import common_kernel
from kCuteDSL.dsl import cute, cutlass
from kCuteDSL.types import CuteTensorLike

from enjade.backend.math import common as math
from enjade.backend.math.common import dot


@common_kernel
@cute.jit
def vec(
    x: float | Numeric,
    y: float | Numeric,
    z: float | Numeric,
    scalar: Constexpr[type[Numeric]] = cutlass.Float32,
) -> TensorSSA:
    v = cute.make_rmem_tensor(cute.make_layout((3,)), scalar)
    v[0], v[1], v[2] = scalar(x), scalar(y), scalar(z)
    # Build the SSA indexing layout before a vector enters divergent branches.
    result = v.load()
    _ = result[0]
    return result


@common_kernel
@cute.jit
def unit(a: int | Integer) -> TensorSSA:
    return vec(a == 0, a == 1, a == 2)


@common_kernel
@cute.jit
def cross(a: TensorSSA, b: TensorSSA) -> TensorSSA:
    out = cute.make_rmem_tensor(cute.make_layout((3,)), a.element_type)
    math.cross(a, b, out)
    return out.load()


@common_kernel
@cute.jit
def norm(v: CuteTensorLike | TensorSSA) -> float | Float:
    return cute.math.sqrt(dot(v, v))


@common_kernel
@cute.jit
def sat(x: float | Float) -> float | Float:
    return min(1.0, max(0.0, x))


@common_kernel
@cute.jit
def poly(x: float | Float) -> float | Float:
    p = max(1.0 - x * x, 0.0)
    return p * p * p


@common_kernel
@cute.jit
def weight(x: TensorSSA) -> float | Float:
    return 1.30844116 * poly(x[0]) * poly(x[1]) * poly(x[2])


@common_kernel
@cute.jit
def hit(
    start: TensorSSA, end: TensorSSA, a: TensorSSA, b: TensorSSA, c: TensorSSA
) -> tuple[bool | Boolean, float | Float, TensorSSA]:
    e, f, d = b - a, c - a, end - start
    n = cross(e, f)
    den = dot(d, n)
    valid = cutlass.Boolean(False)
    time, y, z = cutlass.Float32(0), cutlass.Float32(0), cutlass.Float32(0)
    if abs(den) >= 1e-18:
        u = dot(a - start, n) / den
        if u >= -1e-5 and u <= 1.00001:
            r = start - a + d * u
            inv = 1.0 / dot(n, n)
            y, z = dot(cross(r, f), n) * inv, dot(cross(e, r), n) * inv
            valid = y >= -1e-5 and z >= -1e-5 and y + z <= 1.00001
            time = sat(u)
    return valid, time, vec(1.0 - y - z, y, z)
