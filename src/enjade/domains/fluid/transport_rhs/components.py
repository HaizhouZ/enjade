"""Atomic reservation of an active pressure row."""

from cutlass.cute import Int32, Integer, Pointer
from kCuteDSL.core import KernelComponent
from kCuteDSL.dsl import cute

from enjade.domains.fluid.transport_rhs.spec import RhsSpec


class Counter(KernelComponent[RhsSpec]):
    def __init__(self, spec: RhsSpec, address: Pointer) -> None:
        super().__init__(spec, address)
        self._address = address

    def __getitem__(self, request: tuple[int | Integer, Int32]) -> Int32:
        index, value = request
        return cute.arch.atomic_add(self._address + index, value)
