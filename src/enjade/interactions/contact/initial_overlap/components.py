"""Reserve an overlap report row with a true atomic increment."""

from cutlass.cute import Int32, Pointer
from kCuteDSL.core import KernelComponent
from kCuteDSL.dsl import cute, cutlass

from enjade.interactions.contact.initial_overlap.spec import OverlapSpec


class OverlapCounter(KernelComponent[OverlapSpec]):
    def __init__(self, spec: OverlapSpec, pointer: Pointer) -> None:
        super().__init__(spec, pointer)
        self._pointer = pointer

    @cute.jit
    def reserve(self) -> Int32:
        return cute.arch.atomic_add(self._pointer, cutlass.Int32(1)) + 1
