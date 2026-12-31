"""Copy one coordinate of a potentially strided frame."""

from cutlass.cute import Integer
from kCuteDSL.core import GMemRead, GMemWrite, common_kernel
from kCuteDSL.dsl import cute
from kCuteDSL.types import F32


@common_kernel
@cute.jit
def record_row(
    source: GMemRead[F32],
    target: GMemWrite[F32],
    frame: Integer,
    index: Integer,
    count: int | Integer,
    width: int | Integer,
) -> None:
    if index < count * width:
        target.store(
            source.load((0, index // width, index % width)),
            (frame, index // width, index % width),
        )
