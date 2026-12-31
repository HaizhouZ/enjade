"""Atomic reductions for active rows and their packed seed."""

from cutlass.cute import Integer, Pointer
from kCuteDSL.core import KernelComponent
from kCuteDSL.dsl import cute, cutlass

from enjade.solver.hybrid_dat.selection.spec import SelectionSpec


class SelectionCounters(KernelComponent[SelectionSpec]):
    def __init__(
        self,
        spec: SelectionSpec,
        missing: Pointer,
        best: Pointer,
        seed: Pointer,
    ) -> None:
        super().__init__(spec, missing, best, seed)

        self.missing = missing
        self.best = best
        self.seed = seed

    @cute.jit
    def miss(self) -> None:
        cute.arch.atomic_add(self.missing, cutlass.Int32(1))

    @cute.jit
    def nominate(self, j: Integer, key: Integer) -> None:
        cute.arch.atomic_max(self.best + j, key)

    @cute.jit
    def mark(self, col: Integer) -> Integer:
        return cute.arch.atomic_or(self.seed + (9 + col), cutlass.Int32(2))

    @cute.jit
    def add(self, n: Integer, added: Integer) -> None:
        cute.arch.atomic_add(self.seed + (9 + n), added)


class FailureFlag(KernelComponent[SelectionSpec]):
    def __init__(self, spec: SelectionSpec, address: Pointer) -> None:
        super().__init__(spec, address)
        self.address = address

    def __setitem__(self, index: int, value: Integer) -> None:
        cute.arch.atomic_exch(self.address + index, value)
