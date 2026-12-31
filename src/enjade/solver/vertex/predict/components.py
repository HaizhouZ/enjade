"""Optional rigid-body prediction inputs and atomic plane counts."""

from cutlass.cute import Int32, Int64, Pointer
from kCuteDSL.core import KernelComponent
from kCuteDSL.dsl import cute, cutlass

from enjade.solver.vertex.predict.spec import PredictSpec


class PlaneCounts(KernelComponent[PredictSpec]):
    def __init__(self, spec: PredictSpec, address: Pointer, stride: Int64) -> None:
        super().__init__(spec, address, stride)
        self._address, self._stride = address, stride

    @cute.jit
    def add(self, world: Int32) -> None:
        cute.arch.atomic_add(self._address + world * self._stride, cutlass.Int32(1))
