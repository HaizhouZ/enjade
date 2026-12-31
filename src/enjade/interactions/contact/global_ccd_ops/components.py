"""Atomic minimum for the plane time-of-impact reduction."""

from cutlass.cute import Float32, Integer, Pointer
from kCuteDSL.core import KernelComponent
from kCuteDSL.dsl import cute

from enjade.interactions.contact.global_ccd_ops.spec import CcdSpec


class AlphaMinimum(KernelComponent[CcdSpec]):
    def __init__(self, spec: CcdSpec, pointer: Pointer) -> None:
        super().__init__(spec, pointer)
        self._pointer = pointer

    @cute.jit
    def apply(self, index: int | Integer, value: Float32) -> None:
        cute.arch.atomic_fmin(self._pointer + index, value)
