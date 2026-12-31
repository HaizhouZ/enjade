"""Index packed contact features consistently for scheduling and DAT."""

from cutlass.cute import Integer
from kCuteDSL.core import GMemRead, common_kernel
from kCuteDSL.dsl import cute, cutlass
from kCuteDSL.types import I32

from enjade.core.fields.spec import Field


@common_kernel
@cute.jit
def primary_vertex(
    I: GMemRead[I32],
    primary: int | Integer,
    triangles: int | Integer,
    k: int | Integer,
) -> Integer:
    v = cutlass.Int32(0)
    if primary < triangles:
        v = I.load(I.load(Field.surface_tri_indices) + 3 * primary + k)
    else:
        v = I.load(
            I.load(Field.surface_edge_indices) + 4 * (primary - triangles) + 2 + k
        )
    return v


@common_kernel
@cute.jit
def joint_tile_slot(column: int | Integer, row: int | Integer) -> int | Integer:
    return column * 32 + (row & 31)
