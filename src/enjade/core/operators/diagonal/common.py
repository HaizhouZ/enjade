from cutlass.cute import Float
from kCuteDSL.core import common_kernel
from kCuteDSL.dsl import cute, cutlass
from kCuteDSL.types import CuteTensorLike

from enjade.backend.math.common import sym_index


@common_kernel
@cute.jit
def contact_diagonal(
    accum: CuteTensorLike,
    weight: float | Float,
    material: CuteTensorLike,
    force: CuteTensorLike,
    tangent: CuteTensorLike,
) -> None:
    """J=(weight I, material[0] I, ...) without forming a 3x12 matrix."""
    # Ten material-coordinate products, each multiplying the same symmetric K.
    # Keep only their six independent entries until the existing publication.
    for a in cutlass.range_constexpr(4):
        left = weight if a == 0 else material[max(0, a - 1)]
        for i in cutlass.range_constexpr(3):
            accum[3 * a + i] += left * force[i]
        for b in cutlass.range_constexpr(a, 4):
            right = weight if b == 0 else material[max(0, b - 1)]
            for i in cutlass.range_constexpr(3):
                for j in cutlass.range_constexpr(i, 3):
                    accum[12 + 6 * sym_index(a, b, 4) + sym_index(i, j, 3)] += (
                        left * right * tangent[i, j]
                    )
