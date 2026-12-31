"""FP64 shared storage for interface reductions."""

from kCuteDSL.core import SmemWorkspace
from kCuteDSL.types import F64, CuteTensorLike

from enjade.interactions.fluid_solid.coupling_ops.spec import CouplingSpec


class CouplingWorkspace(SmemWorkspace[CouplingSpec, F64]):
    def __init__(self, spec: CouplingSpec, scratch: CuteTensorLike) -> None:
        super().__init__(spec, (scratch,), alignment_bytes=8)
