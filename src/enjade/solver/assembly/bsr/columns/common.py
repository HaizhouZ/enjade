"""Find a column in one sorted BSR row."""

from cutlass.cute import Int32
from kCuteDSL.core import GMemReadWrite, common_kernel
from kCuteDSL.dsl import cute, cutlass
from kCuteDSL.types import I32


@common_kernel
@cute.jit
def find_column(
    metadata: GMemReadWrite[I32], begin: Int32, end: Int32, column: Int32
) -> Int32:
    low = cutlass.Int32(begin)
    high = cutlass.Int32(end)
    while low < high:
        middle = (low + high) // 2
        if metadata.load((middle, 0)) < column:
            low = middle + 1
        else:
            high = middle
    return low
