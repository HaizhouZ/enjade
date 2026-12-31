"""Traversal from a binary BVH node to one of its eight wide children."""

from kCuteDSL.core import GMemRead, GMemWrite, KernelComponent
from kCuteDSL.dsl import cute, cutlass
from kCuteDSL.types import I32, IndexLike

from enjade.core.geometry.wide_bvh.spec import WideBvhSpec


class WideChildren(KernelComponent[WideBvhSpec]):
    def __init__(
        self, spec: WideBvhSpec, tree: GMemRead[I32], children: GMemWrite[I32]
    ) -> None:
        super().__init__(spec, tree, children)
        self._tree = tree
        self._children = children

    @cute.jit
    def visit(self, world: IndexLike, node: IndexLike, lane: IndexLike) -> None:
        child = cutlass.Int32(node)
        valid = cutlass.Boolean(True)
        for level in cutlass.range_constexpr(3):
            if child >= 0:
                if cutlass.Int32(self._tree.load((world, child, 3))) < 0:
                    child = cutlass.Int32(
                        self._tree.load((world, child, lane >> 2 - level & 1))
                    )
                elif lane & (1 << 3 - level) - 1 != 0:
                    valid = False
        self._children.store(child if valid else -1, (world, node, 0, lane))
        self._children.store(-1, (world, node, 1, lane))
        if valid and child >= 0:
            primitive = cutlass.Int32(self._tree.load((world, child, 3)))
            self._children.store(
                primitive
                if primitive >= 0
                else -cutlass.Int32(self._tree.load((world, child, 2))) - 1,
                (world, node, 1, lane),
            )
