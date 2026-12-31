"""Atomic row reservation and nonnegative floating minimum."""

from cutlass.cute import Int32, Integer, Pointer, Uint32
from kCuteDSL.core import KernelComponent
from kCuteDSL.dsl import cute

from enjade.domains.mpm.mpm_chords.spec import LocalSpec


class Counter(KernelComponent[LocalSpec]):
    def __init__(self, spec: LocalSpec, address: Pointer) -> None:
        super().__init__(spec, address)
        self._address = address

    def __getitem__(self, request: tuple[int | Integer, Int32]) -> Int32:
        index, value = request
        return cute.arch.atomic_add(self._address + index, value)

    def __setitem__(self, index: int | Integer, value: Int32) -> None:
        cute.arch.atomic_add(self._address + index, value)


class Minimum(KernelComponent[LocalSpec]):
    def __init__(self, spec: LocalSpec, address: Pointer) -> None:
        super().__init__(spec, address)
        self._address = address

    def __setitem__(self, index: int | Integer, value: Uint32) -> None:
        cute.arch.atomic_min(self._address + index, value)
