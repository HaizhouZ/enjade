"""Atomic error reporting during contact compliance evaluation."""

from cutlass.cute import Integer, Pointer
from kCuteDSL.core import KernelComponent
from kCuteDSL.dsl import cute, cutlass

from enjade.interactions.contact.evaluation_ops.spec import EvaluationSpec


class DiagnosticFlags(KernelComponent[EvaluationSpec]):
    def __init__(
        self, spec: EvaluationSpec, pointer: Pointer, world_stride: int | Integer
    ) -> None:
        super().__init__(spec, pointer, world_stride)
        self._pointer, self._world_stride = pointer, world_stride

    @cute.jit
    def invalid(self, world: int | Integer) -> None:
        cute.arch.atomic_or(
            self._pointer + world * self._world_stride, cutlass.Int32(2)
        )
