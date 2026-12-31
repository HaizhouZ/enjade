"""Atomic wall reaction accumulation."""

from cutlass.cute import Float32, Integer, Pointer
from kCuteDSL.core import KernelComponent
from kCuteDSL.dsl import cute

from enjade.domains.fluid.transport_wall.spec import WallSpec


class ImpulseAdd(KernelComponent[WallSpec]):
    def __init__(self, spec: WallSpec, address: Pointer) -> None:
        super().__init__(spec, address)
        self._address = address

    def __setitem__(self, index: int | Integer, value: Float32) -> None:
        cute.arch.atomic_add(self._address + index, value)
