"""Armijo acceptance for normalized and quadrature work."""

from cutlass.cute import Boolean, Float
from kCuteDSL.core import common_kernel
from kCuteDSL.dsl import cute


@common_kernel
@cute.jit
def accepts_work(
    work: Float, slope: Float, amount: Float, error: Float
) -> bool | Boolean:
    return (
        slope < 0
        and cute.math.isfinite(slope)
        and cute.math.isfinite(work)
        and error >= 0
        and cute.math.isfinite(work.dtype(error))
        and work + error <= 1e-4 * amount * slope
        and error <= 0.01 * max(-work, work.dtype(1e-14))
    )
