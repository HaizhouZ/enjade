"""Initialize per-world state for a joint row build."""

from cutlass.cute import Float32, Int32
from kCuteDSL.core import GMemRead, GMemWrite, common_kernel
from kCuteDSL.dsl import cute, cutlass
from kCuteDSL.types import F32, I32, CuteTensorLike


@common_kernel
@cute.jit
def initialize_rows(
    next_values: GMemWrite[F32],
    previous: GMemWrite[F32],
    work: GMemWrite[I32],
    running0: GMemWrite[I32],
    running1: GMemWrite[I32],
    world: Int32,
    index: Int32,
    nq: Int32,
) -> None:
    if index < nq:
        previous.store(0.0, (world, index))
        next_values.store(0.0, (world, index))
    if index < 4:
        work.store(0, (world, index))
    if index == 0:
        running0.store(1, world)
        running1.store(0, world)


@common_kernel
@cute.jit
def point_motion(
    motion: GMemRead[F32],
    world: Int32,
    body: Int32,
    local: CuteTensorLike,
    normal: CuteTensorLike,
) -> Float32:
    result = cutlass.Float32(0.0)
    for i in cutlass.range_constexpr(3):
        displacement = cutlass.Float32(motion.load((world, body, i)))
        for j in cutlass.range_constexpr(3):
            displacement += motion.load((world, body, 3 + 3 * j + i)) * local[j]
        result += normal[i] * displacement
    return result
