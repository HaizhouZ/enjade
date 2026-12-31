"""Atomic linked-list and moment updates for MPM grid splitting."""

from cutlass.cute import Float32, Int32, Integer, Pointer, Uint64
from kCuteDSL.core import KernelComponent, KernelSpec
from kCuteDSL.dsl import cute


class Exchange[S: KernelSpec](KernelComponent[S]):
    def __init__(self, spec: S, address: Pointer) -> None:
        super().__init__(spec, address)
        self._address = address

    def __getitem__(self, request: tuple[int | Integer, Int32]) -> Int32:
        index, value = request
        return cute.arch.atomic_exch(self._address + index, value)


class AddFloat[S: KernelSpec](KernelComponent[S]):
    def __init__(self, spec: S, address: Pointer) -> None:
        super().__init__(spec, address)
        self._address = address

    def __setitem__(self, index: int | Integer, value: Float32) -> None:
        cute.arch.atomic_add(self._address + index, value)


class Reserve[S: KernelSpec](KernelComponent[S]):
    def __init__(self, spec: S, address: Pointer) -> None:
        super().__init__(spec, address)
        self._address = address

    def __getitem__(self, amount: Int32) -> Int32:
        return cute.arch.atomic_add(self._address, amount)


class AddInt[S: KernelSpec](KernelComponent[S]):
    def __init__(self, spec: S, address: Pointer) -> None:
        super().__init__(spec, address)
        self._address = address

    def __setitem__(self, index: int | Integer, value: Int32) -> None:
        cute.arch.atomic_add(self._address + index, value)


class MaxInt[S: KernelSpec](KernelComponent[S]):
    def __init__(self, spec: S, address: Pointer) -> None:
        super().__init__(spec, address)
        self._address = address

    def __setitem__(self, index: int | Integer, value: Int32) -> None:
        cute.arch.atomic_max(self._address + index, value)


class MaxUint64[S: KernelSpec](KernelComponent[S]):
    def __init__(self, spec: S, address: Pointer) -> None:
        super().__init__(spec, address)
        self._address = address

    def __setitem__(self, index: int | Integer, value: Uint64) -> None:
        cute.arch.atomic_max(self._address + index, value)
