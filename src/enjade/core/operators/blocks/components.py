"""Borrowed atomic counters used when retiring contact rows."""

from cutlass.cute import Float32, Int32, Integer, Pointer
from kCuteDSL.core import KernelComponent
from kCuteDSL.dsl import cute, cutlass
from kCuteDSL.types import IndexLike

from enjade.backend.device.spec import Addressable
from enjade.core.operators.blocks.spec import FactorSpec, RetirementSpec


class RetirementStatus(KernelComponent[RetirementSpec]):
    def __init__(self, spec: RetirementSpec, address: Pointer) -> None:
        super().__init__(spec, address)
        self._address = address

    def __setitem__(self, index: IndexLike, value: IndexLike) -> None:
        cute.arch.atomic_or(self._address + cutlass.Int32(index), cutlass.Int32(value))


class RetirementCounter(KernelComponent[RetirementSpec]):
    def __init__(self, spec: RetirementSpec, address: Pointer) -> None:
        super().__init__(spec, address)
        self._address = address

    def __getitem__(self, index: IndexLike) -> Int32:
        return cute.arch.atomic_add(
            self._address + cutlass.Int32(index), cutlass.Int32(1)
        )


class RetirementControl(KernelComponent[RetirementSpec]):
    def __init__(self, spec: RetirementSpec, address: Pointer) -> None:
        super().__init__(spec, address)
        self._address = address

    @cute.jit
    def mark_changed(self) -> None:
        cute.arch.atomic_or(self._address + 3, cutlass.Int32(1))


class MaterialFactors(KernelComponent[FactorSpec]):
    """Read volume factors by row and surface factors by field plane."""

    def __init__(self, spec: FactorSpec, storage: Addressable) -> None:
        count = cute.size(storage, mode=[0])
        super().__init__(spec, storage, count)
        self._storage = storage
        self._count = count

    def __getitem__(self, key: tuple[int | Integer, int | Integer, bool]) -> Float32:
        element, field, tetrahedral = key
        if cutlass.const_expr(tetrahedral):
            return cutlass.Float32(self._storage[element, field])
        pointer = self._storage.iterator + element + field * self._count
        return cutlass.Float32(cute.make_tensor(pointer, cute.make_layout((1,)))[0])
