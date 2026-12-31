"""Atomic insertion into vertex incidence lists."""

from cutlass.cute import Int32, Pointer
from kCuteDSL.core import KernelComponent
from kCuteDSL.dsl import cute
from kCuteDSL.types import IndexLike

from enjade.interactions.contact.point_normal_dat.spec import PointDatSpec


class HeadExchange(KernelComponent[PointDatSpec]):
    def __init__(self, spec: PointDatSpec, ptr: Pointer, stride: IndexLike) -> None:
        super().__init__(spec, ptr, stride)
        self._ptr = ptr
        self._stride = stride

    @cute.jit
    def exchange(self, world: IndexLike, vertex: IndexLike, value: Int32) -> Int32:
        return cute.arch.atomic_exch(self._ptr + world * self._stride + vertex, value)
