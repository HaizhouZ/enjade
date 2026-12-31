"""Atomic sparse transfer destinations."""

from cutlass.cute import Float32, Int32, Integer, Pointer, Uint32
from kCuteDSL.core import KernelComponent
from kCuteDSL.dsl import cute

from enjade.domains.mpm.mpm_apic.spec import TransferSpec


class AddFloat(KernelComponent[TransferSpec]):
    def __init__(self, spec: TransferSpec, address: Pointer) -> None:
        super().__init__(spec, address)
        self._address = address

    def __getitem__(self, request: tuple[int | Integer, Float32]) -> Float32:
        index, value = request
        return cute.arch.atomic_add(self._address + index, value)

    def __setitem__(self, index: int | Integer, value: Float32) -> None:
        cute.arch.atomic_add(self._address + index, value)


class AddInt(KernelComponent[TransferSpec]):
    def __init__(self, spec: TransferSpec, address: Pointer) -> None:
        super().__init__(spec, address)
        self._address = address

    def __getitem__(self, request: tuple[int | Integer, Int32]) -> Int32:
        index, value = request
        return cute.arch.atomic_add(self._address + index, value)

    def __setitem__(self, index: int | Integer, value: Int32) -> None:
        cute.arch.atomic_add(self._address + index, value)


class OrBits(KernelComponent[TransferSpec]):
    def __init__(self, spec: TransferSpec, address: Pointer) -> None:
        super().__init__(spec, address)
        self._address = address

    def __setitem__(self, index: int | Integer, value: Uint32) -> None:
        cute.arch.atomic_or(self._address + index, value)
