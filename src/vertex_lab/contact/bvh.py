"""Eight-way traversal topology and conservative leaf projection bounds."""
# ruff: noqa: E741

import tilelang.language.common as T

from vertex_lab.aot.declarations import export_methods, variants
from vertex_lab.common.fields import Field
from vertex_lab.contact.geometry import vertex_shape


class WideChildrenAlgo:
    _worlds, _nodes = T.dynamic("worlds nodes")
    Tree = T.Tensor((_worlds, _nodes, 4), "int32")
    Children = T.Tensor((_worlds, _nodes, 2, 8), "int32")

    @variants(())
    def wide_children(self):
        with T.Kernel(T.ceildiv(self._nodes * 8, 128), self._worlds, threads=128) as (
            _block,
            world,
        ):
            for _lane in T.Parallel(128):
                index = _block * 128 + _lane
                node, lane = (index // 8, index % 8)
                if node < self._nodes:
                    child = T.alloc_var("int32", init=node)
                    valid = T.alloc_var("bool", init=True)
                    for level in T.unroll(3):
                        if child >= 0:
                            if self.Tree[world, child, 3] < 0:
                                child = self.Tree[world, child, lane >> 2 - level & 1]
                            elif lane & (1 << 3 - level) - 1 != 0:
                                valid = False
                    self.Children[world, node, 0, lane] = T.if_then_else(
                        valid, child, -1
                    )
                    self.Children[world, node, 1, lane] = -1
                    if valid and child >= 0:
                        primitive = self.Tree[world, child, 3]
                        self.Children[world, node, 1, lane] = T.if_then_else(
                            primitive >= 0, primitive, -self.Tree[world, child, 2] - 1
                        )


@T.macro
def diagonal_bounds(motion, Q, F, vertex, axis, predict, result):
    # Six face diagonals: x+y, x-y, x+z, x-z, y+z, y-z.
    a = T.if_then_else(axis < 4, 0, 1)
    b = T.if_then_else(axis < 2, 1, 2)
    sign = 1 - 2 * (axis % 2)
    world, Delta, I = motion.world, motion.displacement, motion.integers
    start = Q[vertex, a] + sign * Q[vertex, b]
    end_a = Q[vertex, a] + Delta[world, vertex, a]
    end_b = Q[vertex, b] + Delta[world, vertex, b]
    if F is not None:
        end_a = T.if_then_else(
            predict != 0, F[I[Field.inertia] + 3 * vertex + a], end_a
        )
        end_b = T.if_then_else(
            predict != 0, F[I[Field.inertia] + 3 * vertex + b], end_b
        )
    end = end_a + sign * end_b
    bend = 2 * Delta[world, vertex, 3] if motion.curved else 0.0
    result[0] = T.min(start, end) - bend
    result[1] = T.max(start, end) + bend
    shape = vertex_shape(I, vertex) if motion.analytic else -1
    if motion.analytic and shape >= 0:
        for side in T.unroll(2):
            result[side] = (
                Delta[world, vertex, 4 + 3 * side + a]
                + sign
                * Delta[
                    world, vertex, 4 + 3 * T.if_then_else(sign > 0, side, 1 - side) + b
                ]
            )
    scale = T.max(
        1.0, T.abs(Q[vertex, a]) + T.abs(Q[vertex, b]) + T.abs(end_a) + T.abs(end_b)
    )
    result[0] -= 8e-6 * scale
    result[1] += 8e-6 * scale


@T.macro
def update_leaf_dop(kind, primitive, motion, Q, F, predict, Dop, reset, slack):
    I, world = motion.integers, motion.world
    for axis in T.unroll(6):
        lo = T.alloc_var("float32", init=T.infinity("float32"))
        hi = T.alloc_var("float32", init=-T.infinity("float32"))
        for h in T.unroll(3 if kind == 0 else 2):
            vertex = (
                I[I[Field.surface_tri_indices] + primitive * 3 + h]
                if kind == 0
                else I[I[Field.surface_edge_indices] + primitive * 4 + h + 2]
            )
            extent = T.alloc_local((2,), "float32")
            diagonal_bounds(motion, Q, F, vertex, axis, predict, extent)
            lo = T.min(lo, extent[0])
            hi = T.max(hi, extent[1])
        if reset:
            Dop[world, primitive, axis, 0] = lo
            Dop[world, primitive, axis, 1] = hi
        else:
            Dop[world, primitive, axis, 0] = T.min(
                Dop[world, primitive, axis, 0], lo - 2 * slack
            )
            Dop[world, primitive, axis, 1] = T.max(
                Dop[world, primitive, axis, 1], hi + 2 * slack
            )


globals().update(export_methods(WideChildrenAlgo))
