"""Block-local scratch used by preparation reductions."""

from kCuteDSL.core import SmemWorkspace
from kCuteDSL.types import F32, I32, CuteTensorLike

from enjade.solver.assembly.element_init.spec import ElementInitSpec


class FloatReductionWorkspace(SmemWorkspace[ElementInitSpec, F32]):
    def __init__(self, spec: ElementInitSpec, scratch: CuteTensorLike) -> None:
        super().__init__(spec, (scratch,), alignment_bytes=4)


class IntegerReductionWorkspace(SmemWorkspace[ElementInitSpec, I32]):
    def __init__(self, spec: ElementInitSpec, scratch: CuteTensorLike) -> None:
        super().__init__(spec, (scratch,), alignment_bytes=4)
