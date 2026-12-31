"""Atomic reduction of pressure PCG scalars."""

from cutlass.cute import Float32, Integer, Pointer
from kCuteDSL.core import KernelComponent
from kCuteDSL.dsl import cute

from enjade.domains.fluid.pressure.spec import PressureSpec


class PressureSum(KernelComponent[PressureSpec]):
    def __init__(self, spec: PressureSpec, address: Pointer) -> None:
        super().__init__(spec, address)
        self._address = address

    def __setitem__(self, index: int | Integer, value: Float32) -> None:
        cute.arch.atomic_add(self._address + index, value)
