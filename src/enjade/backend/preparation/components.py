"""Unique-row counts and edge validation flags share a strided buffer."""

from cutlass.cute import Int32, Int64, Pointer
from kCuteDSL.core import KernelComponent
from kCuteDSL.dsl import cute

from enjade.backend.preparation.spec import OrderSpec


class GroupOutput(KernelComponent[OrderSpec]):
    def __init__(
        self, spec: OrderSpec, addr: Pointer, stride: Int64, offset: Int32
    ) -> None:
        super().__init__(spec, addr, stride, offset)
        self._start = addr
        self._stride = stride
        self._offset = offset

    def __setitem__(self, index: int, value: Int32) -> None:
        if index == 0:
            cute.make_tensor(
                self._start + self._offset * self._stride, cute.make_layout((1,))
            )[0] = value
        else:
            assert index == 2
            cute.arch.atomic_or(self._start + (self._offset + 2) * self._stride, value)
