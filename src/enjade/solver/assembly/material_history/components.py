"""Atomic publication of non-finite material history."""

from cutlass.cute import Pointer
from kCuteDSL.core import KernelComponent
from kCuteDSL.dsl import cute, cutlass
from kCuteDSL.types import IndexLike

from enjade.solver.assembly.material_history.spec import MaterialHistorySpec


class HistoryError(KernelComponent[MaterialHistorySpec]):
    def __init__(self, spec: MaterialHistorySpec, address: Pointer) -> None:
        super().__init__(spec, address)
        self._address = address

    def __setitem__(self, index: IndexLike, value: IndexLike) -> None:
        cute.arch.atomic_max(self._address + cutlass.Int32(index), cutlass.Int32(value))
