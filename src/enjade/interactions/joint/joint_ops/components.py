"""Atomic diagnostic reports for joint operators."""

from cutlass.cute import Integer, Pointer
from kCuteDSL.core import KernelComponent
from kCuteDSL.dsl import cute, cutlass

from enjade.interactions.joint.joint_ops.spec import (
    JointInitSpec,
    JointIOStateSpec,
    JointStateSpec,
)


class JointError(KernelComponent[JointInitSpec]):
    def __init__(self, spec: JointInitSpec, pointer: Pointer) -> None:
        super().__init__(spec, pointer)
        self._pointer = pointer

    @cute.jit
    def invalid(self) -> None:
        cute.arch.atomic_or(self._pointer, cutlass.Int32(1))


class JointDiagnostic(KernelComponent[JointStateSpec | JointIOStateSpec]):
    def __init__(
        self,
        spec: JointStateSpec | JointIOStateSpec,
        pointer: Pointer,
        stride: int | Integer,
    ) -> None:
        super().__init__(spec, pointer, stride)
        self._pointer, self._stride = pointer, stride

    @cute.jit
    def invalid(self, world: int | Integer) -> None:
        cute.arch.atomic_add(self._pointer + world * self._stride, cutlass.Int32(1))
