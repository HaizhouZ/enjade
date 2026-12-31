"""Four warp totals for a vertex completion block."""

from kCuteDSL.core import SmemWorkspace
from kCuteDSL.types import I32, CuteTensorLike

from enjade.solver.vertex.complete.spec import CompleteSpec


class CountWorkspace(SmemWorkspace[CompleteSpec, I32]):
    def __init__(self, spec: CompleteSpec, values: CuteTensorLike) -> None:
        super().__init__(spec, (values,), alignment_bytes=4)
