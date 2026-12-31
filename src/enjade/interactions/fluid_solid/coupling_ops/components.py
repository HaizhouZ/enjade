"""Atomic momentum and spin accumulation."""

from cutlass.cute import Float, Integer, Pointer, TensorSSA
from kCuteDSL.core import KernelComponent
from kCuteDSL.dsl import cute, cutlass

from enjade.interactions.fluid_solid.coupling_ops.spec import CouplingSpec


class AtomicMomentum(KernelComponent[CouplingSpec]):
    def __init__(self, spec: CouplingSpec, pointer: Pointer) -> None:
        super().__init__(spec, pointer)
        self._pointer = pointer

    @cute.jit
    def add(self, i: int | Integer, x: TensorSSA) -> None:
        for k in cutlass.range_constexpr(3):
            cute.arch.atomic_add(self._pointer + 3 * i + k, x[k])

    @cute.jit
    def add_scalar(self, i: int | Integer, x: float | Float) -> None:
        cute.arch.atomic_add(self._pointer + i, x)
