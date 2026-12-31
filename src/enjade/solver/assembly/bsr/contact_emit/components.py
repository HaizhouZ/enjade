"""Atomic cursor reservations and support-bit publication."""

from cutlass.cute import Int32, Pointer, Uint32
from kCuteDSL.core import KernelComponent
from kCuteDSL.dsl import cute, cutlass

from enjade.solver.assembly.bsr.contact_emit.spec import EmitSpec


class CursorCounter(KernelComponent[EmitSpec]):
    def __init__(self, spec: EmitSpec, address: Pointer) -> None:
        super().__init__(spec, address)
        self._address = address

    @cute.jit
    def reserve(self, vertex: Int32) -> Int32:
        return cute.arch.atomic_add(self._address + vertex, cutlass.Int32(1))


class SupportFlags(KernelComponent[EmitSpec]):
    def __init__(self, spec: EmitSpec, address: Pointer, stride: Int32) -> None:
        super().__init__(spec, address, stride)
        self._address = address
        self._stride = stride

    @cute.jit
    def mark(self, row: Int32, word: Int32, mask: Uint32) -> None:
        cute.arch.atomic_or(self._address + row * self._stride + word, mask)
