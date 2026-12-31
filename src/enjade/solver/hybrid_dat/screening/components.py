"""Aliased scratch addresses used by the bound and label reductions."""

from cutlass.cute import Integer, Pointer
from kCuteDSL.core import KernelComponent
from kCuteDSL.dsl import cute, cutlass

from enjade.backend.device.spec import Addressable
from enjade.solver.hybrid_dat.screening.spec import ScreenSpec


class Reductions(KernelComponent[ScreenSpec]):
    def __init__(
        self, spec: ScreenSpec, parents: Addressable, counts: Pointer, state: Pointer
    ) -> None:
        super().__init__(spec, parents, counts, state)
        self.parents = parents
        self.counts = counts
        self.state = state

    @cute.jit
    def invalidate(self) -> None:
        cute.arch.atomic_exch(self.state, cutlass.Int32(0))

    @cute.jit
    def count(self, root: Integer) -> None:
        cute.arch.atomic_add(self.counts + root, cutlass.Int32(1))
