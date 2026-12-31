"""Per-thread material factors and their initialized-field mask."""

from cutlass.cute import Boolean, Float32, Int32
from kCuteDSL.core import GMemWrite, KernelComponent
from kCuteDSL.dsl import cute, cutlass
from kCuteDSL.types import F32, CuteTensorLike

from enjade.solver.assembly.element_material.spec import ElementMaterialSpec


class ElementFactors(KernelComponent[ElementMaterialSpec]):
    def __init__(
        self, spec: ElementMaterialSpec, values: CuteTensorLike, mask: CuteTensorLike
    ) -> None:
        super().__init__(spec, values, mask)
        self._values = values
        self._mask = mask

    @cute.jit
    def store(self, value: float | Float32, field: int | Int32) -> None:
        values = self._values
        values[field] = value
        mask = self._mask
        mask[0] = mask[0] | (cutlass.Uint32(1) << field)

    @cute.jit
    def load(self, field: int | Int32) -> Float32:
        return self._values[field]

    @cute.jit
    def present(self, field: int | Int32) -> Boolean:
        return (self._mask[0] & (cutlass.Uint32(1) << field)) != 0


class SurfaceFactors(KernelComponent[ElementMaterialSpec]):
    """Write the transposed surface layout through its strided view."""

    def __init__(self, spec: ElementMaterialSpec, values: CuteTensorLike) -> None:
        view: GMemWrite[F32] = GMemWrite(values, alignment_bytes=4)
        super().__init__(spec, view)
        self._view = view

    @cute.jit
    def store(self, value: Float32, element: Int32, field: int) -> None:
        self._view.store(value, (element, field))
