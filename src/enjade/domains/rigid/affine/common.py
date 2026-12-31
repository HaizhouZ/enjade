"""Register-local affine body algebra."""

from cutlass.cute import Float, Integer
from kCuteDSL.core import common_kernel
from kCuteDSL.dsl import cute, cutlass
from kCuteDSL.types import CuteTensorLike

from enjade.backend.views.common import local_arrays


@common_kernel
@cute.jit
def second_moment(inertia: CuteTensorLike, output: CuteTensorLike) -> None:
    trace = inertia[0, 0] + inertia[1, 1] + inertia[2, 2]
    for i in cutlass.range_constexpr(3):
        for j in cutlass.range_constexpr(3):
            output[i, j] = 0.5 * trace * cutlass.Float32(i == j) - inertia[i, j]


@common_kernel
@cute.jit
def mass_entry(
    mass: float | Float, moment: CuteTensorLike, a: int | Integer, b: int | Integer
) -> float | Float:
    part_a, part_b = (a // 3, b // 3)
    value = cutlass.Float32(0.0)
    if a % 3 == b % 3:
        if part_a == 0 and part_b == 0:
            value = mass
        elif part_a > 0 and part_b > 0:
            value = moment[part_a - 1, part_b - 1]
    return value


@common_kernel
@cute.jit
def orthogonality(
    state: CuteTensorLike,
    coefficient: float | Float,
    energy: CuteTensorLike,
    gradient: CuteTensorLike,
    exact: CuteTensorLike,
    positive: CuteTensorLike,
) -> None:
    """Actual quartic energy/gradient and its exact and GN Hessians."""
    A, C, left = local_arrays(3, (3, 3))
    for i in cutlass.range_constexpr(3):
        for j in cutlass.range_constexpr(3):
            A[i, j] = state[3 + 3 * j + i]
    energy[0] = 0.0
    for i in cutlass.range_constexpr(3):
        for j in cutlass.range_constexpr(3):
            C[i, j] = -cutlass.Float32(i == j)
            left[i, j] = 0.0
            for k in cutlass.range_constexpr(3):
                C[i, j] += A[k, i] * A[k, j]
                left[i, j] += A[i, k] * A[j, k]
            energy[0] += coefficient * C[i, j] * C[i, j]
    for a in cutlass.range(12):
        gradient[a] = 0.0
        for b in cutlass.range(12):
            exact[a, b], positive[a, b] = (0.0, 0.0)
    for i in cutlass.range_constexpr(3):
        for j in cutlass.range_constexpr(3):
            a = 3 + 3 * j + i
            for k in cutlass.range_constexpr(3):
                gradient[a] += 4.0 * coefficient * A[i, k] * C[k, j]
            for k in cutlass.range_constexpr(3):
                for column in cutlass.range_constexpr(3):
                    b = 3 + 3 * column + k
                    positive[a, b] = (
                        4.0
                        * coefficient
                        * (
                            A[i, column] * A[k, j]
                            + cutlass.Float32(j == column) * left[i, k]
                        )
                    )
                    exact[a, b] = (
                        positive[a, b]
                        + 4.0 * coefficient * cutlass.Float32(i == k) * C[column, j]
                    )
