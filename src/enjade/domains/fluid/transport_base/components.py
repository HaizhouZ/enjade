"""Atomic integer scheduling operations."""

from cutlass.cute import Int32, Integer, Pointer
from kCuteDSL.core import KernelComponent
from kCuteDSL.dsl import cute, cutlass

from enjade.domains.fluid.transport_base.spec import BaseSpec


class IntegerAtomic(KernelComponent[BaseSpec]):
    def __init__(self, spec: BaseSpec, address: Pointer) -> None:
        super().__init__(spec, address)
        self._address = address

    def __getitem__(self, request: tuple[int, int | Integer, Int32]) -> Int32:
        op, index, value = request
        if cutlass.const_expr(op == 0):
            return cute.arch.atomic_exch(self._address + index, value)
        return cute.arch.atomic_add(self._address + index, value)
