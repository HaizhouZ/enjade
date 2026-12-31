"""Atomic row and diagnostic flags for column publication."""

from cutlass.cute import Int32, Pointer
from kCuteDSL.core import KernelComponent
from kCuteDSL.dsl import cute, cutlass

from enjade.solver.assembly.bsr.columns.spec import ColumnsSpec


class ColumnFlags(KernelComponent[ColumnsSpec]):
    def __init__(self, spec: ColumnsSpec, rows: Pointer, diagnostic: Pointer) -> None:
        super().__init__(spec, rows, diagnostic)
        self._rows = rows
        self._diagnostic = diagnostic

    @cute.jit
    def mark_upper(self, column: Int32) -> None:
        cute.arch.atomic_or(self._rows + 4 * column + 3, cutlass.Int32(2))

    @cute.jit
    def missing(self) -> None:
        cute.arch.atomic_add(self._diagnostic, cutlass.Int32(1))


class DiagnosticCounter(KernelComponent[ColumnsSpec]):
    def __init__(self, spec: ColumnsSpec, diagnostic: Pointer) -> None:
        super().__init__(spec, diagnostic)
        self._diagnostic = diagnostic

    @cute.jit
    def missing(self) -> None:
        cute.arch.atomic_add(self._diagnostic, cutlass.Int32(1))
