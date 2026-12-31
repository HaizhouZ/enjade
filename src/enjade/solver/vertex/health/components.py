"""Atomic publication of non-finite vertex state."""

from cutlass.cute import Int32, Pointer
from kCuteDSL.core import KernelComponent
from kCuteDSL.dsl import cute, cutlass

from enjade.solver.vertex.health.spec import HealthSpec


class HealthFlags(KernelComponent[HealthSpec]):
    def __init__(
        self,
        spec: HealthSpec,
        address: Pointer,
        world_stride: Int32,
        field_stride: Int32,
    ) -> None:
        super().__init__(spec, address, world_stride, field_stride)
        self._address = address
        self._world_stride = world_stride
        self._field_stride = field_stride

    @cute.jit
    def mark(self, world: Int32) -> None:
        cute.arch.atomic_or(
            self._address + world * self._world_stride + 2 * self._field_stride,
            cutlass.Int32(2),
        )
