"""Scatter each vertex to its earliest incident leaf."""

from cutlass.cute import Pointer
from kCuteDSL.core import KernelComponent
from kCuteDSL.dsl import cute
from kCuteDSL.types import IndexLike

from enjade.interactions.contact.bvh.spec import TreeSpec


class LeafRanks(KernelComponent[TreeSpec]):
    def __init__(self, spec: TreeSpec, ptr: Pointer, stride: IndexLike) -> None:
        super().__init__(spec, ptr, stride)
        self._ptr = ptr
        self._stride = stride

    def __setitem__(self, vertex: IndexLike, row: IndexLike) -> None:
        cute.arch.atomic_min(self._ptr + vertex * self._stride, row)
