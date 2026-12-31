"""Apply accepted joint fractions identically for standalone and fused publication."""

from cutlass.cute import Integer
from kCuteDSL.core import GMemRead, GMemReadWrite, common_kernel
from kCuteDSL.dsl import cute
from kCuteDSL.types import F32, I32


@common_kernel
@cute.jit
def publish_coordinate(
    fractions: GMemRead[F32],
    motion: GMemRead[F32] | GMemReadWrite[F32],
    columns: GMemRead[I32],
    status: GMemRead[I32] | GMemReadWrite[I32],
    anchor: GMemReadWrite[F32],
    world: Integer,
    body: Integer,
    axis: Integer,
) -> None:
    if status.load((world, 2)) == 0:
        column = columns.load(body)
        if column >= 0:
            value = cute.math.fma(
                motion.load((world, body, axis)),
                fractions.load((world, column)),
                anchor.load((world, body, axis)),
            )
            anchor.store(value, (world, body, axis))
