"""Atomic component union and fluid reductions."""

from cutlass.cute import Float32, Int32, Integer, Pointer
from kCuteDSL.core import KernelComponent
from kCuteDSL.dsl import cute, cutlass

from enjade.domains.fluid.transport_components.spec import ComponentSpec


class UnionFind(KernelComponent[ComponentSpec]):
    def __init__(self, spec: ComponentSpec, address: Pointer, offset: Int32) -> None:
        super().__init__(spec, address, offset)
        self._address = address
        self._offset = offset

    @cute.jit
    def root(self, index: int | Integer) -> int | Integer:
        running = cutlass.Boolean(True)
        while index != 0 and running:
            parent = cute.arch.atomic_add(
                self._address + self._offset + index, cutlass.Int32(0)
            )
            running = parent != index
            index = parent
        return index

    @cute.jit
    def unite(self, first: int | Integer, second: int | Integer) -> None:
        running = cutlass.Boolean(True)
        while running:
            first, second = self.root(first), self.root(second)
            if first == second:
                running = False
            else:
                high = max(first, second)
                running = (
                    cute.arch.atomic_cas(
                        self._address + self._offset + high,
                        cmp=high,
                        val=min(first, second),
                    )
                    != high
                )


class FloatAdd(KernelComponent[ComponentSpec]):
    def __init__(self, spec: ComponentSpec, address: Pointer) -> None:
        super().__init__(spec, address)
        self._address = address

    def __setitem__(self, index: int | Integer, value: Float32) -> None:
        cute.arch.atomic_add(self._address + index, value)
