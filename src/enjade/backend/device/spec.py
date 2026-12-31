"""Addressable tensor contract for native CuTe memory instructions."""

from typing import Protocol, runtime_checkable

from cutlass._mlir_helpers.arith import ArithValue
from cutlass.cute import Layout, Numeric, Pointer
from kCuteDSL.types import CuteTensorLike, IndexLike


@runtime_checkable
class Addressable(CuteTensorLike, Protocol):
    @property
    def element_type(self) -> type[Numeric]: ...
    @property
    def iterator(self) -> Pointer: ...

    @property
    def stride(self) -> tuple[IndexLike, ...]: ...
    @property
    def layout(self) -> Layout: ...


class PredicateReduction(Protocol):
    """NVVM single-predicate reduction result."""

    @property
    def res(self) -> ArithValue: ...
