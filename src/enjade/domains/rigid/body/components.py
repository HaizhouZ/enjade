"""Atomic diagnostics for each simulation world."""

from cutlass.cute import Pointer
from kCuteDSL.core import KernelComponent
from kCuteDSL.dsl import cute
from kCuteDSL.types import IndexLike

from enjade.domains.rigid.body.spec import BodyBulkSpec


class DiagnosticFlags(KernelComponent[BodyBulkSpec]):
    def __init__(self, spec: BodyBulkSpec, address: Pointer, stride: IndexLike) -> None:
        super().__init__(spec, address, stride)
        self._address = address
        self._stride = stride

    def __setitem__(self, world: IndexLike, value: IndexLike) -> None:
        cute.arch.atomic_or(self._address + self._stride * world, value)
