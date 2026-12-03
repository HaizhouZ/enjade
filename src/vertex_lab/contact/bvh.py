"""Eight-way traversal topology and conservative leaf projection bounds."""
# ruff: noqa: E741

import cutlass
from cutlass import cute
from cutlass.runtime import make_fake_stream
import cuda.bindings.driver as cuda

from vertex_lab.aot.declarations import variants
from vertex_lab.common.fields import Field
from vertex_lab.contact.geometry import vertex_shape


@cute.kernel
def _wide_children(Tree: cute.Tensor, Children: cute.Tensor):
    block = cute.arch.block_idx()[0]
    world = cute.arch.block_idx()[1]
    for thread in range(cute.arch.thread_idx()[0], 128, cute.arch.block_dim()[0]):
        index = block * 128 + thread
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
def diagonal_bounds(motion, Q, F, vertex, axis, predict, result):
    # Six face diagonals: x+y, x-y, x+z, x-z, y+z, y-z.
    a = (0 if axis < 4 else 1)
    b = (1 if axis < 2 else 2)
    sign = 1 - 2 * (axis % 2)
    world, Delta, I = motion.world, motion.displacement, motion.integers
    start = Q[vertex, a] + sign * Q[vertex, b]
    end_a = Q[vertex, a] + Delta[world, vertex, a]
    end_b = Q[vertex, b] + Delta[world, vertex, b]
    if F is not None:
        end_a = (F[I[Field.inertia] + 3 * vertex + a] if predict != 0 else end_a)
        end_b = (F[I[Field.inertia] + 3 * vertex + b] if predict != 0 else end_b)
    end = end_a + sign * end_b
    bend = 2 * Delta[world, vertex, 3] if motion.curved else 0.0
    result[0] = min(start, end) - bend
    result[1] = max(start, end) + bend
    shape = vertex_shape(I, vertex) if motion.analytic else -1
    if motion.analytic and shape >= 0:
        for side in cutlass.range_constexpr(2):
            result[side] = (
                Delta[world, vertex, 4 + 3 * side + a]
                + sign
                * Delta[
                    world, vertex, 4 + 3 * (side if sign > 0 else 1 - side) + b
                ]
            )
    scale = max(
        1.0, abs(Q[vertex, a]) + abs(Q[vertex, b]) + abs(end_a) + abs(end_b)
    )
    result[0] -= 8e-6 * scale
    result[1] += 8e-6 * scale


@cute.jit
def body_box_bound(motion, vertex, a, b, sign, side, start, end):
    """Coordinate-box support used by hybrid spatial search (model units)."""
    step, world = motion.displacement, motion.world
    first = step[world, vertex, a]
    second = sign * step[world, vertex, b]
    rounding = 2e-6 * (abs(start) + abs(end) + step[world, vertex, 3]) + 1e-6
    value = min(end, start + min(0.0, first) + min(0.0, second)) - rounding
    if side != 0:
        value = max(end, start + max(0.0, first) + max(0.0, second)) + rounding
    return value


@cute.jit
def body_box_diagonal(motion, Q, F, vertex, axis, predict, result):
    a, b = (0 if axis < 4 else 1), (1 if axis < 2 else 2)
    sign = 1 - 2 * (axis % 2)
    start = Q[vertex, a] + sign * Q[vertex, b]
    d, world = motion.displacement, motion.world
    end = start + d[world, vertex, a] + sign * d[world, vertex, b]
    if cutlass.const_expr(F is not None):
        if predict != 0:
            at = motion.integers[Field.inertia] + 3 * vertex
            end = F[at + a] + sign * F[at + b]
    for side in cutlass.range_constexpr(2):
        result[side] = body_box_bound(motion, vertex, a, b, sign, side, start, end)
    # Analytic proxies carry swept shape support bounds rather than the
    # mesh-vertex chord represented by the first three displacement entries.
    if motion.analytic and vertex_shape(motion.integers, vertex) >= 0:
        diagonal_bounds(motion, Q, F, vertex, axis, predict, result)


@cute.jit
def update_leaf_dop(kind, primitive, motion, Q, F, predict, Dop, reset, slack, body_box: cutlass.Constexpr = False):
    I, world = motion.integers, motion.world
    for axis in cutlass.range_constexpr(6):
        lo = cutlass.Float32(cutlass.Float32(float("inf")))
        hi = cutlass.Float32(-cutlass.Float32(float("inf")))
        for h in cutlass.range_constexpr(3 if kind == 0 else 2):
            vertex = (
                I[I[Field.surface_tri_indices] + primitive * 3 + h]
                if kind == 0
                else I[I[Field.surface_edge_indices] + primitive * 4 + h + 2]
            )
            extent = cute.make_rmem_tensor(cute.make_layout((2,)), cutlass.Float32)
            if cutlass.const_expr(body_box):
                body_box_diagonal(motion, Q, F, vertex, axis, predict, extent)
            else:
                diagonal_bounds(motion, Q, F, vertex, axis, predict, extent)
            lo = min(lo, extent[0])
            hi = max(hi, extent[1])
        if reset:
            Dop[world, primitive, axis, 0] = lo
            Dop[world, primitive, axis, 1] = hi
        else:
            Dop[world, primitive, axis, 0] = min(
                Dop[world, primitive, axis, 0], lo - 2 * slack
            )
            Dop[world, primitive, axis, 1] = max(
                Dop[world, primitive, axis, 1], hi + 2 * slack
            )
