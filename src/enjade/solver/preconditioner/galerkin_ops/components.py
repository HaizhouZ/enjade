"""Borrowed atomic destinations for topology and diagnostics."""

from cutlass.cute import Pointer
from kCuteDSL.core import KernelComponent
from kCuteDSL.dsl import cute, cutlass
from kCuteDSL.types import IndexLike

from enjade.solver.preconditioner.galerkin_ops.spec import GalerkinSpec


class AtomicMaximum(KernelComponent[GalerkinSpec]):
    def __init__(self, spec: GalerkinSpec, address: Pointer) -> None:
        super().__init__(spec, address)
        self._address = address

    def __setitem__(self, index: IndexLike, value: IndexLike) -> None:
        cute.arch.atomic_max(self._address + cutlass.Int32(index), cutlass.Int32(value))


class DiagnosticCounter(KernelComponent[GalerkinSpec]):
    def __init__(self, spec: GalerkinSpec, address: Pointer) -> None:
        super().__init__(spec, address)
        self._address = address

    @cute.jit
    def increment(self) -> None:
        cute.arch.atomic_add(self._address, cutlass.Int32(1))
