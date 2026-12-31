"""Material moduli used during initialization."""

from cutlass.cute import Float64, Integer
from kCuteDSL.core import GMemRead, common_kernel
from kCuteDSL.dsl import cute, cutlass
from kCuteDSL.types import I32


@common_kernel
@cute.jit
def moduli(young: Float64, poisson: Float64) -> tuple[Float64, Float64]:
    mu = young / (2 * (1 + poisson))
    return mu, mu / (1 - 2 * poisson)


@common_kernel
@cute.jit
def geometry_row(
    layout: GMemRead[I32],
    grid_count: int | Integer,
    id_count: int | Integer,
    row: int | Integer,
) -> int | Integer:
    return (
        row
        if row < layout.load(0)
        else grid_count + id_count + row - cutlass.Int32(layout.load(0))
    )
