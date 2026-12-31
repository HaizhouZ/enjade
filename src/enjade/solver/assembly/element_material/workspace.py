"""Warp-transposed factors for volume-element assembly."""

from kCuteDSL.core import SmemWorkspace
from kCuteDSL.types import F32, CuteTensorLike

from enjade.solver.assembly.element_material.spec import ElementMaterialSpec


class FactorWorkspace(SmemWorkspace[ElementMaterialSpec, F32]):
    def __init__(self, spec: ElementMaterialSpec, values: CuteTensorLike) -> None:
        super().__init__(spec, (values,), alignment_bytes=4)
