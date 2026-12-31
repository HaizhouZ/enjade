"""Deterministic lexicographic comparison of local vectors."""

from cutlass.cute import Boolean
from kCuteDSL.core import common_kernel
from kCuteDSL.dsl import cute
from kCuteDSL.types import CuteTensorLike


@common_kernel
@cute.jit
def greater(a: CuteTensorLike, b: CuteTensorLike) -> bool | Boolean:
    return a[0] > b[0] or (
        a[0] == b[0] and (a[1] > b[1] or (a[1] == b[1] and a[2] > b[2]))
    )
