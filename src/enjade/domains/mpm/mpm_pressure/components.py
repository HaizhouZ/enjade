"""Atomic reservation and area accumulation."""

from cutlass.cute import Float32, Int32, Integer, Pointer
from kCuteDSL.core import KernelComponent
from kCuteDSL.dsl import cute

from enjade.domains.mpm.mpm_pressure.spec import PressureSpec


class Counter(KernelComponent[PressureSpec]):
    def __init__(self, spec: PressureSpec, address: Pointer) -> None:
        super().__init__(spec, address)
        self._address = address

    def __setitem__(self, index: int, value: Int32) -> None:
        cute.arch.atomic_add(self._address + index, value)

    def __getitem__(self, request: tuple[int, Int32]) -> Int32:
        index, increment = request
        return cute.arch.atomic_add(self._address + index, increment)


class VectorAdd(KernelComponent[PressureSpec]):
    def __init__(self, spec: PressureSpec, address: Pointer) -> None:
        super().__init__(spec, address)
        self._address = address

    def __setitem__(self, index: int | Integer, value: Float32) -> None:
        cute.arch.atomic_add(self._address + index, value)
