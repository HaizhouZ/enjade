"""Borrowed atomic counters for compact BSR topology preparation."""

from cutlass.cute import Int32, Pointer
from kCuteDSL.core import KernelComponent
from kCuteDSL.dsl import cute, cutlass
from kCuteDSL.types import IndexLike

from enjade.solver.assembly.element_init.spec import ElementInitSpec


class RowIncrements(KernelComponent[ElementInitSpec]):
    """Atomically increment a row count at the legacy contiguous row offset."""

    def __init__(self, spec: ElementInitSpec, address: Pointer) -> None:
        super().__init__(spec, address)
        self._address = address

    def __setitem__(self, index: IndexLike, value: IndexLike) -> None:
        cute.arch.atomic_add(self._address + cutlass.Int32(index), cutlass.Int32(value))


class MaterialError(KernelComponent[ElementInitSpec]):
    """Publish a non-finite material value with an atomic maximum."""

    def __init__(self, spec: ElementInitSpec, address: Pointer) -> None:
        super().__init__(spec, address)
        self._address = address

    def __setitem__(self, index: IndexLike, value: IndexLike) -> None:
        cute.arch.atomic_max(self._address + cutlass.Int32(index), cutlass.Int32(value))


class RowReservations(KernelComponent[ElementInitSpec]):
    """Atomically reserve a column slot and return its previous offset."""

    def __init__(self, spec: ElementInitSpec, address: Pointer) -> None:
        super().__init__(spec, address)
        self._address = address

    def __getitem__(self, index: IndexLike) -> Int32:
        return cute.arch.atomic_add(
            self._address + cutlass.Int32(index), cutlass.Int32(1)
        )


class MetadataFlags(KernelComponent[ElementInitSpec]):
    """Atomically publish flags in the shared topology metadata."""

    def __init__(self, spec: ElementInitSpec, address: Pointer) -> None:
        super().__init__(spec, address)
        self._address = address

    def __setitem__(self, index: IndexLike, value: IndexLike) -> None:
        cute.arch.atomic_or(self._address + cutlass.Int32(index), cutlass.Int32(value))
