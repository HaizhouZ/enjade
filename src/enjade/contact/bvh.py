"""Eight-way traversal topology and conservative leaf projection bounds."""
# ruff: noqa: E741

import cutlass
from cutlass import cute
from cutlass.runtime import make_fake_stream
import cuda.bindings.driver as cuda

from enjade.aot.declarations import variants
from enjade.common.fields import Field
from enjade.contact.geometry import vertex_shape


@cute.jit
def outside_root(lo, hi, lower, upper, padding):
    """Conservative axis rejection for ordinary and cached swept VT queries."""
    scale = max(1.0, max(max(abs(lo), abs(hi)), max(abs(lower), abs(upper))))
    pad = padding + 4e-6 * scale
    return lo > upper + pad or hi < lower - pad


class SegmentBounds:
    """Extra columns following the analytic swept box in search_delta."""
    start = 10
    end = 13
    radius = 16
    width = 17


@cute.kernel
def _wide_children(Tree: cute.Tensor, Children: cute.Tensor):
    block = cute.arch.block_idx()[0]
    world = cute.arch.block_idx()[1]
    index = block * 128 + cute.arch.thread_idx()[0]
    node, lane = index // 8, index % 8
    if node < cute.size(Tree, mode=[1]):
        child = cutlass.Int32(node)
        valid = cutlass.Boolean(True)
        for level in cutlass.range_constexpr(3):
            if child >= 0:
                if cutlass.Int32(Tree[world, child, 3]) < 0:
                    child = cutlass.Int32(Tree[world, child, lane >> 2 - level & 1])
                elif lane & (1 << 3 - level) - 1 != 0:
                    valid = False
        Children[world, node, 0, lane] = child if valid else -1
        Children[world, node, 1, lane] = -1
        if valid and child >= 0:
            primitive = cutlass.Int32(Tree[world, child, 3])
            Children[world, node, 1, lane] = (
                primitive if primitive >= 0 else -cutlass.Int32(Tree[world, child, 2]) - 1
            )


@variants(())
@cute.jit
def wide_children(tree: cute.Pointer, children: cute.Pointer,
                  worlds: cutlass.Int32, nodes: cutlass.Int32,
                  tree_world: cutlass.Int64, tree_node: cutlass.Int64,
                  tree_field: cutlass.Int64, children_world: cutlass.Int64,
                  children_node: cutlass.Int64, children_side: cutlass.Int64,
                  children_lane: cutlass.Int64, stream: cuda.CUstream):
    tree_tensor = cute.make_tensor(
        tree, cute.make_layout((worlds, nodes, 4), stride=(tree_world, tree_node, tree_field))
    )
    children_tensor = cute.make_tensor(
        children,
        cute.make_layout((worlds, nodes, 2, 8),
                         stride=(children_world, children_node, children_side, children_lane)),
    )
    if worlds > 0 and nodes > 0:
        _wide_children(tree_tensor, children_tensor).launch(
            grid=[cute.ceil_div(nodes * 8, 128), worlds, 1],
            block=[128, 1, 1], stream=stream,
        )


def aot_exports():
    yield wide_children, (), "contact_bvh_wide_children"


def aot_arguments(function, choices):
    pointer = cute.runtime.make_ptr(cutlass.Int32, 0, cute.AddressSpace.gmem)
    stream = make_fake_stream()
    return (pointer, pointer, cutlass.Int32(0), cutlass.Int32(0),
            cutlass.Int64(0), cutlass.Int64(0), cutlass.Int64(0), cutlass.Int64(0),
            cutlass.Int64(0), cutlass.Int64(0), cutlass.Int64(0), stream)


@cute.jit
def body_box_bound(motion, vertex, a, b, sign, side, start, end):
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


@cute.jit
def diagonal_bounds(motion, Q, F, vertex, axis, predict, result, body_box: cutlass.Constexpr):
    """Project the swept vertex or analytic proxy onto one of six face diagonals."""
    a, b = (0 if axis < 4 else 1), (1 if axis < 2 else 2)
    sign = 1 - 2 * (axis % 2)
    w, delta, I = motion.world, motion.displacement, motion.integers
    start = Q[vertex, a] + sign * Q[vertex, b]
    da, db = delta[w, vertex, a], delta[w, vertex, b]
    end_a, end_b = Q[vertex, a] + da, Q[vertex, b] + db
    end = start + da + sign * db if body_box else end_a + sign * end_b
    if cutlass.const_expr(F is not None):
        if predict != 0:
            at = I[Field.inertia] + 3 * vertex
            end_a, end_b = F[at + a], F[at + b]
            end = end_a + sign * end_b
    proxy = motion.analytic and vertex_shape(I, vertex) >= 0
    if proxy:
        for side in cutlass.range_constexpr(2):
            other = side if sign > 0 else 1 - side
            result[side] = delta[w, vertex, 4 + 3 * side + a] + sign * delta[w, vertex, 4 + 3 * other + b]
        if cute.size(delta, mode=[2]) == SegmentBounds.width:
            # Intersect the box projection with the capsule projection.
            # Diagonals are unnormalised, so the radial support is sqrt(2) r.
            p = delta[w, vertex, SegmentBounds.start + a] + sign * delta[w, vertex, SegmentBounds.start + b]
            q = delta[w, vertex, SegmentBounds.end + a] + sign * delta[w, vertex, SegmentBounds.end + b]
            extent = 1.414214 * delta[w, vertex, SegmentBounds.radius]
            result[0] = max(result[0], min(p, q) - extent)
            result[1] = min(result[1], max(p, q) + extent)
    elif cutlass.const_expr(body_box):
        for side in cutlass.range_constexpr(2):
            result[side] = body_box_bound(motion, vertex, a, b, sign, side, start, end)
    else:
        bend = 2 * delta[w, vertex, 3] if motion.curved else 0.0
        result[0], result[1] = min(start, end) - bend, max(start, end) + bend
    if not body_box or proxy:
        scale = max(1.0, abs(Q[vertex, a]) + abs(Q[vertex, b]) + abs(end_a) + abs(end_b))
        result[0] -= 8e-6 * scale
        result[1] += 8e-6 * scale


@cute.jit
def leaf_vertex(I, kind: cutlass.Constexpr, primitive, h):
    if cutlass.const_expr(kind == 0):
        vertex = I[I[Field.surface_tri_indices] + primitive * 3 + h]
    else:
        vertex = I[I[Field.surface_edge_indices] + primitive * 4 + h + 2]
    return vertex


@cute.jit
def update_leaf_dop(kind, primitive, motion, Q, F, predict, Dop, reset, slack, body_box: cutlass.Constexpr = False):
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
        if reset:
            Dop[world, primitive, axis, 0] = lo
            Dop[world, primitive, axis, 1] = hi
        else:
            Dop[world, primitive, axis, 0] = min(Dop[world, primitive, axis, 0], lo - 2 * slack)
            Dop[world, primitive, axis, 1] = max(Dop[world, primitive, axis, 1], hi + 2 * slack)
