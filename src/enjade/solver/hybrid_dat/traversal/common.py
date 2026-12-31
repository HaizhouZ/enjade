"""Separating axes for swept mesh and capsule candidates."""

from cutlass.cute import Boolean, Float, Integer
from kCuteDSL.core import common_kernel
from kCuteDSL.dsl import cute, cutlass
from kCuteDSL.types import CuteTensorLike

from enjade.backend.math.common import dot
from enjade.backend.views.common import local_arrays
from enjade.core.geometry.simplex.common import projected_gap, segment_witness
from enjade.core.geometry.wide_bvh.spec import SEGMENT_START


@common_kernel
@cute.jit
def separated(
    kind: int | Integer,
    values: CuteTensorLike,
    axis: CuteTensorLike,
    scale: float | Float,
    radius: float | Float,
    slack: float | Float,
) -> bool | Boolean:
    length = cute.math.sqrt(dot(axis, axis))
    one_norm = abs(axis[0]) + abs(axis[1]) + abs(axis[2])
    limit = radius * length + 2 * slack * one_norm + 1e-6 * scale * max(1.0, one_norm)
    return projected_gap(kind, values) > limit


@common_kernel
@cute.jit
def segment_separated(
    delta: CuteTensorLike,
    a: int | Integer,
    b: int | Integer,
    margin: float | Float,
    slack: float | Float,
    start: int = SEGMENT_START,
) -> bool | Boolean:
    # Use the existing EE projection test on the two capsule axes. The
    # witness proposes an axis only. Both complete segments must separate.
    p, q, r, s, left, right, axis = local_arrays(7)
    scale = cutlass.Float32(1)
    for k in cutlass.range_constexpr(3):
        p[k], q[k] = delta[a, start + k], delta[a, start + 3 + k]
        r[k], s[k] = delta[b, start + k], delta[b, start + 3 + k]
        scale = max(scale, abs(p[k]), abs(q[k]), abs(r[k]), abs(s[k]))
    segment_witness(p, q, r, s, left, right)
    for k in cutlass.range_constexpr(3):
        axis[k] = left[k] - right[k]
    (values,) = local_arrays(1, (4,))
    values[0], values[1] = dot(p, axis), dot(q, axis)
    values[2], values[3] = dot(r, axis), dot(s, axis)
    return separated(
        1,
        values,
        axis,
        scale,
        delta[a, start + 6] + delta[b, start + 6] + margin,
        slack,
    )
