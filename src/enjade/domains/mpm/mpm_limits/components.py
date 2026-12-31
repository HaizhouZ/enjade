"""Atomic minimum for nonnegative floating bounds stored as unsigned bits."""

from cutlass.cute import Integer, Pointer, Uint32
from kCuteDSL.core import KernelComponent, KernelSpec
from kCuteDSL.dsl import cute


class AlphaMinimum[S: KernelSpec](KernelComponent[S]):
    def __init__(self, spec: S, address: Pointer) -> None:
        super().__init__(spec, address)
        self._address = address

    def __setitem__(self, index: int | Integer, value: Uint32) -> None:
        cute.arch.atomic_min(self._address + index, value)
