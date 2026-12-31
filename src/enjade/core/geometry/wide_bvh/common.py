"""Shared swept-bound geometry for BVH queries."""

from cutlass.base_dsl.typing import Constexpr
from cutlass.cute import Boolean, Float, Integer
from kCuteDSL.core import GMemRead, GMemReadWrite, common_kernel
from kCuteDSL.dsl import cute, cutlass
from kCuteDSL.types import F32, CuteTensorLike

from enjade.core.fields.spec import Field
from enjade.core.geometry.distance.common import vertex_shape
from enjade.core.geometry.features.components import MotionBoundsData
from enjade.core.geometry.wide_bvh.spec import (
    SEGMENT_END,
    SEGMENT_RADIUS,
    SEGMENT_START,
    SEGMENT_WIDTH,
)


@common_kernel
@cute.jit
def outside_root(
    lo: float | Float,
    hi: float | Float,
    lower: float | Float,
    upper: float | Float,
    padding: float | Float,
) -> bool | Boolean:
    """Conservative axis rejection for ordinary and cached swept VT queries."""
    scale = max(1.0, max(max(abs(lo), abs(hi)), max(abs(lower), abs(upper))))
    pad = padding + 4e-6 * scale
    return lo > upper + pad or hi < lower - pad


@common_kernel
@cute.jit
def body_box_bound(
    motion: MotionBoundsData,
    vertex: int | Integer,
    a: int | Integer,
    b: int | Integer,
    sign: int | Integer,
    side: int | Integer,
    start: float | Float,
    end: float | Float,
) -> float | Float:
    """Coordinate-box support used by hybrid spatial search (model units)."""
    step, world = motion.displacement, motion.world
    first = step[world, vertex, a]
    second = sign * step[world, vertex, b]
    rounding = 2e-6 * (abs(start) + abs(end) + step[world, vertex, 3]) + 1e-6
    # With independently truncated grid nodes, the displacement of a
    # dependent sample can leave its chord box by the cancelled motion.
    if motion.integers[Field.dat_group] != 0:
        rounding += (1 + abs(sign)) * step[world, vertex, 3]
    value = min(end, start + min(0.0, first) + min(0.0, second)) - rounding
    if side != 0:
        value = max(end, start + max(0.0, first) + max(0.0, second)) + rounding
    return value


@common_kernel
@cute.jit
def diagonal_bounds(
    motion: MotionBoundsData,
    Q: CuteTensorLike,
    F: CuteTensorLike | None,
    vertex: int | Integer,
    axis: int | Integer,
    predict: int | Integer,
    result: CuteTensorLike,
    body_box: Constexpr[bool],
) -> None:
    """Project the swept vertex or analytic proxy onto one of six face diagonals."""
    a, b = (0 if axis < 4 else 1), (1 if axis < 2 else 2)
    sign = 1 - 2 * (axis % 2)
    w, delta, I = motion.world, motion.displacement, motion.integers
    start = Q[vertex, a] + sign * Q[vertex, b]
    da, db = delta[w, vertex, a], delta[w, vertex, b]
    end_a, end_b = Q[vertex, a] + da, Q[vertex, b] + db
    end = start + da + sign * db if body_box else end_a + sign * end_b
    if cutlass.const_expr(F is not None):
        assert F is not None
        predict_active = predict != 0
        if predict_active:
            at = I[Field.inertia] + 3 * vertex
            end_a, end_b = F[at + a], F[at + b]
            end = end_a + sign * end_b
    proxy = (
        motion.analytic and vertex_shape(GMemRead(I, alignment_bytes=4), vertex) >= 0
    )
    if proxy:
        for side in cutlass.range_constexpr(2):
            other = side if sign > 0 else 1 - side
            result[side] = (
                delta[w, vertex, 4 + 3 * side + a]
                + sign * delta[w, vertex, 4 + 3 * other + b]
            )
        if cute.size(delta, mode=[2]) == SEGMENT_WIDTH:
            # Intersect the box projection with the capsule projection.
            # Diagonals are unnormalised, so the radial support is sqrt(2) r.
            p = (
                delta[w, vertex, SEGMENT_START + a]
                + sign * delta[w, vertex, SEGMENT_START + b]
            )
            q = (
                delta[w, vertex, SEGMENT_END + a]
                + sign * delta[w, vertex, SEGMENT_END + b]
            )
            extent = 1.414214 * delta[w, vertex, SEGMENT_RADIUS]
            result[0] = max(result[0], min(p, q) - extent)
            result[1] = min(result[1], max(p, q) + extent)
    elif cutlass.const_expr(body_box):
        for side in cutlass.range_constexpr(2):
            result[side] = body_box_bound(motion, vertex, a, b, sign, side, start, end)
    else:
        bend = 2 * delta[w, vertex, 3] if motion.curved else 0.0
        result[0], result[1] = min(start, end) - bend, max(start, end) + bend
    if not body_box or proxy:
        scale = max(
            1.0, abs(Q[vertex, a]) + abs(Q[vertex, b]) + abs(end_a) + abs(end_b)
        )
        result[0] -= 8e-6 * scale
        result[1] += 8e-6 * scale


@common_kernel
@cute.jit
def leaf_vertex(
    I: CuteTensorLike, kind: Constexpr[int], primitive: int | Integer, h: int | Integer
) -> int | Integer:
    if cutlass.const_expr(kind == 0):
        vertex = I[I[Field.surface_tri_indices] + primitive * 3 + h]
    else:
        vertex = I[I[Field.surface_edge_indices] + primitive * 4 + h + 2]
    return vertex


@common_kernel
@cute.jit
def update_leaf_dop(
    kind: Constexpr[int],
    primitive: int | Integer,
    motion: MotionBoundsData,
    Q: CuteTensorLike,
    F: CuteTensorLike | None,
    predict: int | Integer,
    Dop: GMemReadWrite[F32],
    reset: bool | Boolean,
    slack: float | Float,
    body_box: Constexpr[bool] = False,
) -> None:
    I, world = motion.integers, motion.world
    # Analytic proxies use one index repeated three times. Accumulate
    # the first projection once, then only visit distinct mesh corners.
    first = leaf_vertex(I, kind, primitive, 0)
    for axis in cutlass.range_constexpr(6):
        extent = cute.make_rmem_tensor(cute.make_layout((2,)), cutlass.Float32)
        diagonal_bounds(motion, Q, F, first, axis, predict, extent, body_box)
        lo, hi = extent[0], extent[1]
        for h in cutlass.range_constexpr(1, 3 if kind == 0 else 2):
            vertex = leaf_vertex(I, kind, primitive, h)
            if not motion.analytic or vertex != first:
                diagonal_bounds(motion, Q, F, vertex, axis, predict, extent, body_box)
                lo = min(lo, extent[0])
                hi = max(hi, extent[1])
        lower = (world, primitive, axis, 0)
        upper = (world, primitive, axis, 1)
        if reset:
            Dop.store(lo, lower)
            Dop.store(hi, upper)
        else:
            Dop.store(min(Dop.load(lower), lo - 2 * slack), lower)
            Dop.store(max(Dop.load(upper), hi + 2 * slack), upper)
