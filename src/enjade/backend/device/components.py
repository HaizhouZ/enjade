"""Write-only atomic reductions over a borrowed device address."""

from cutlass.cute import Int32, Integer, Pointer
from kCuteDSL.core import KernelComponent, KernelSpec
from kCuteDSL.dsl import cute
from kCuteDSL.types import IndexLike


class AtomicFlags[S: KernelSpec](KernelComponent[S]):
    """Combine validation flags into one word without losing concurrent errors."""

    def __init__(self, spec: S, address: Pointer) -> None:
        super().__init__(spec, address)
        self._address = address

    def __setitem__(self, index: int, value: IndexLike) -> None:
        cute.arch.atomic_or(self._address + index, value)


class AtomicCounts[S: KernelSpec](KernelComponent[S]):
    """A scatter destination for a strided column of integer counts."""

    def __init__(self, spec: S, address: Pointer, stride: IndexLike) -> None:
        super().__init__(spec, address, stride)
        self._address = address
        self._stride = stride

    def __setitem__(self, index: IndexLike, value: IndexLike) -> None:
        cute.arch.atomic_add(self._address + index * self._stride, value)


class StatusFlags[S: KernelSpec](KernelComponent[S]):
    def __init__(self, spec: S, pointer: Pointer, stride: int | Integer) -> None:
        super().__init__(spec, pointer, stride)
        self._pointer = pointer
        self._stride = stride

    @cute.jit
    def set(self, world: int | Integer, value: Int32) -> None:
        cute.arch.atomic_or(self._pointer + world * self._stride + 2, value)
