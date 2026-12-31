"""BVH8 reductions and swept support shared by queries and refits."""

from cutlass.base_dsl.typing import Constexpr
from cutlass.cute import Float, Float32, Int32, Integer
from kCuteDSL.core import GMemRead, GMemReadWrite, GMemWrite, common_kernel
from kCuteDSL.dsl import cute, cutlass
from kCuteDSL.types import F32, I32, CuteTensorLike

from enjade.backend.views.common import leading_slice, local_arrays
from enjade.core.fields.spec import Field
from enjade.core.geometry.distance.common import search_bound, vertex_shape
from enjade.core.geometry.features.components import MotionBoundsData
from enjade.core.geometry.wide_bvh.common import (
    body_box_bound,
    leaf_vertex,
    update_leaf_dop,
)
from enjade.solver.hybrid_dat.refit.components import AncestorUpdates


@common_kernel
@cute.jit
def dirty_leaf(
    state: MotionBoundsData,
    kind: Constexpr[int],
    primitive: int | Integer,
    arg_data_vertex_dirty: GMemRead[I32],
) -> int | Integer:
    I = state.integers
    changed = cutlass.Int32(0)
    for h in cutlass.range_constexpr(3 if kind == 0 else 2):
        vertex = leaf_vertex(I, kind, primitive, h)
        changed = max(
            changed, cutlass.Int32(arg_data_vertex_dirty.load((state.world, vertex)))
        )
    return changed


@common_kernel
@cute.jit
def coordinate_support(
    motion: MotionBoundsData,
    vertex: int | Integer,
    axis: int | Integer,
    side: int | Integer,
    start: float | Float,
    end: float | Float,
    body_box: Constexpr[bool],
) -> float | Float:
    if cutlass.const_expr(body_box):
        value = body_box_bound(motion, vertex, axis, axis, 0, side, start, end)
        if (
            motion.analytic
            and vertex_shape(GMemRead(motion.integers, alignment_bytes=4), vertex) >= 0
        ):
            value = search_bound(motion, vertex, axis, side, start, end)
    else:
        value = search_bound(motion, vertex, axis, side, start, end)
    return value


@common_kernel
@cute.jit
def vertex_interval(
    state: MotionBoundsData,
    v: int | Integer,
    k: int | Integer,
    Q: CuteTensorLike,
    F: CuteTensorLike | None,
    predict: int | Integer,
    body_box: Constexpr[bool],
) -> tuple[float | Float, float | Float]:
    x = Q[v, k]
    end = x + state.displacement[state.world, v, k]
    if cutlass.const_expr(F is not None):
        assert F is not None
        predict_active = predict != 0
        if predict_active:
            end = F[state.integers[Field.inertia] + 3 * v + k]
    return (
        coordinate_support(state, v, k, 0, x, end, body_box),
        coordinate_support(state, v, k, 1, x, end, body_box),
    )


@common_kernel
@cute.jit
def leaf_interval(
    state: MotionBoundsData,
    kind: Constexpr[int],
    primitive: int | Integer,
    k: int | Integer,
    Q: CuteTensorLike,
    F: CuteTensorLike | None,
    predict: int | Integer,
    body_box: Constexpr[bool],
) -> tuple[float | Float, float | Float]:
    first = leaf_vertex(state.integers, kind, primitive, 0)
    lo, hi = vertex_interval(state, first, k, Q, F, predict, body_box)
    for h in cutlass.range_constexpr(1, 3 if kind == 0 else 2):
        v = leaf_vertex(state.integers, kind, primitive, h)
        if not state.analytic or v != first:
            lower, upper = vertex_interval(state, v, k, Q, F, predict, body_box)
            lo, hi = min(lo, lower), max(hi, upper)
    return lo, hi


@common_kernel
@cute.jit
def grow_leaf_geometry(
    state: MotionBoundsData,
    node: int | Integer,
    kind: Constexpr[int],
    primitive: int | Integer,
    lo: CuteTensorLike,
    hi: CuteTensorLike,
    slack: float | Float,
    body_box: Constexpr[bool],
    box: CuteTensorLike,
    dop: GMemReadWrite[F32],
    positions: CuteTensorLike,
) -> int | Integer:
    positions = leading_slice(positions, state.world)
    update_leaf_dop(
        kind, primitive, state, positions, None, 0, dop, False, slack, body_box
    )
    outside = cutlass.Int32(0)
    for k in cutlass.range_constexpr(3):
        lo[k], hi[k] = leaf_interval(
            state, kind, primitive, k, positions, None, 0, body_box
        )
        if lo[k] < box[node, 0, k] or hi[k] > box[node, 1, k]:
            outside = 1
        lo[k] -= slack
        hi[k] += slack
    if outside != 0:
        for k in cutlass.range_constexpr(3):
            lo[k] = min(box[node, 0, k], lo[k])
            hi[k] = max(box[node, 1, k], hi[k])
            box[node, 0, k], box[node, 1, k] = lo[k], hi[k]
    return outside


@common_kernel
@cute.jit
def refit_leaf(
    state: MotionBoundsData,
    node: int | Integer,
    kind: Constexpr[int],
    primitive: int | Integer,
    box: CuteTensorLike,
    dop: GMemReadWrite[F32],
    Q: CuteTensorLike,
    F: CuteTensorLike | None,
    predict: int | Integer,
    body_box: Constexpr[bool],
) -> None:
    update_leaf_dop(kind, primitive, state, Q, F, predict, dop, True, 0.0, body_box)
    for k in cutlass.range_constexpr(3):
        box[node, 0, k], box[node, 1, k] = leaf_interval(
            state, kind, primitive, k, Q, F, predict, body_box
        )


@common_kernel
@cute.jit
def wide_parent(
    box: CuteTensorLike,
    flags: CuteTensorLike | None,
    wide: CuteTensorLike,
    node: int | Integer,
    bounds: GMemReadWrite[F32],
    dirty_nodes: GMemWrite[I32] | None,
    node_offset: int | Integer,
    shared: Constexpr[bool],
) -> None:
    """Reduce one BVH8 node in an eight-lane group. Missing slots have empty bounds."""
    tid = cute.arch.thread_idx()[0]
    lane = tid % 8
    mask = cutlass.Uint32(255) << (tid % 32 - lane)
    child = wide[node, 0, lane]
    if cutlass.const_expr(flags is not None and dirty_nodes is not None):
        assert flags is not None and dirty_nodes is not None
        dirty = cutlass.Int32(0)
        if child >= 0:
            dirty = flags[child]
        bits = cute.arch.vote_ballot_sync(dirty != 0, mask)
        if lane == 0:
            dirty = cutlass.Int32((bits & mask) != 0)
            flags[node] = dirty
            dirty_nodes.store(dirty, node_offset + node)
    for k in cutlass.range_constexpr(3):
        lower, upper = cutlass.Float32(float("inf")), cutlass.Float32(-float("inf"))
        if child >= 0:
            lower, upper = box[child, 0, k], box[child, 1, k]
        for step in cutlass.range_constexpr(3):
            lower = min(
                lower,
                cute.arch.shuffle_sync_down(
                    lower, 4 >> step, mask=mask, mask_and_clamp=0x181F
                ),
            )
            upper = max(
                upper,
                cute.arch.shuffle_sync_down(
                    upper, 4 >> step, mask=mask, mask_and_clamp=0x181F
                ),
            )
        if lane == 0:
            # Monotone leaf growth makes the union monotone between resets.
            if cutlass.const_expr(shared):
                box[node, 0, k], box[node, 1, k] = lower, upper
            bounds.store(lower, (node, 0, k))
            bounds.store(upper, (node, 1, k))


@common_kernel
@cute.jit
def grow_path(
    kind: Constexpr[int],
    curved: Constexpr[bool],
    analytic: Constexpr[bool],
    arg_Bounds: GMemReadWrite[F32],
    arg_Dop: GMemReadWrite[F32],
    arg_Leaf: GMemRead[I32],
    arg_Tree: GMemRead[I32],
    arg_data_control: GMemRead[I32],
    arg_data_node_dirty: GMemWrite[I32],
    arg_data_query_sizes: GMemWrite[I32],
    arg_data_search_delta: GMemRead[F32],
    arg_data_vertex_dirty: GMemRead[I32],
    arg_integration_integers: GMemRead[I32],
    arg_integration_positions: GMemRead[F32],
    arg_Parents: GMemRead[I32] | None,
    node_offset: Int32,
    slack: Float32,
    arg_Leaf_d1: Int32,
    updates: AncestorUpdates | None,
) -> None:
    "Grid uses leaves alone. Large BVHs propagate changes via eight-way parents."
    tile = cute.arch.block_dim()[0]
    bx, world, _ = cute.arch.block_idx()
    _leaves = arg_Leaf_d1
    bounds = arg_Bounds.load((world, None, None, None))
    if bx == 0 and cute.arch.thread_idx()[0] == 0:
        arg_data_query_sizes.store(0, world)
    I = arg_integration_integers.load((world, None))
    bounds_state = MotionBoundsData(
        I, arg_data_search_delta.load((None, None, None)), world, curved, analytic
    )
    item = bx * tile + cute.arch.thread_idx()[0]
    if item < _leaves and cutlass.Int32(arg_data_control.load((world, 0))) != 0:
        node = arg_Leaf.load((world, item))
        primitive = arg_Tree.load((world, node, 3))
        changed = dirty_leaf(
            bounds_state,
            kind,
            primitive,
            arg_data_vertex_dirty=arg_data_vertex_dirty,
        )
        if changed != 0:
            lo, hi = local_arrays(2)
            outside = grow_leaf_geometry(
                bounds_state,
                node,
                kind,
                primitive,
                lo,
                hi,
                slack,
                False,
                bounds,
                arg_Dop,
                arg_integration_positions.load((None, None, None)),
            )
            arg_data_node_dirty.store(1, (world, node_offset + node))
            if cutlass.const_expr(arg_Parents is not None and updates is not None):
                assert arg_Parents is not None and updates is not None
                node = cutlass.Int32(arg_Parents.load((world, node)))
                while node >= 0:
                    updates.propagate(world, node, node_offset, outside, lo, hi)
                    node = cutlass.Int32(arg_Parents.load((world, node)))
