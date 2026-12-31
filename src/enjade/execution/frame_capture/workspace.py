"""Block-local scratch used by frame reductions."""

from kCuteDSL.core import SmemWorkspace
from kCuteDSL.types import F32, I32, CuteTensorLike

from enjade.execution.frame_capture.spec import SummarySpec


class FloatReductionWorkspace(SmemWorkspace[SummarySpec, F32]):
    def __init__(self, spec: SummarySpec, scratch: CuteTensorLike) -> None:
        super().__init__(spec, (scratch,), alignment_bytes=4)


class IntegerReductionWorkspace(SmemWorkspace[SummarySpec, I32]):
    def __init__(self, spec: SummarySpec, scratch: CuteTensorLike) -> None:
        super().__init__(spec, (scratch,), alignment_bytes=4)
