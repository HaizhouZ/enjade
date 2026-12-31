"""Addressable tensor contract for native CuTe memory instructions."""

from typing import Final, Protocol, runtime_checkable

from cutlass._mlir_helpers.arith import ArithValue
from cutlass.cute import Layout, Numeric, Pointer
from kCuteDSL.aot import SymDim
from kCuteDSL.types import CuteTensorLike, IndexLike

# kCuteDSL creates independent symbolic extents per dynamic row-major input.
# Compact layouts keep their own named dimensions because they share symbols.
ROW_MAJOR: Final = "dynamic_row_major"
DYNAMIC_1D: Final = (SymDim("axis0"),)
DYNAMIC_2D: Final = (*DYNAMIC_1D, SymDim("axis1"))
DYNAMIC_3D: Final = (*DYNAMIC_2D, SymDim("axis2"))
DYNAMIC_4D: Final = (*DYNAMIC_3D, SymDim("axis3"))
DYNAMIC_6D: Final = (*DYNAMIC_4D, SymDim("axis4"), SymDim("axis5"))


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
