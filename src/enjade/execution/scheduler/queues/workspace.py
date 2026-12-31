"""One maximum per warp, shared by both convergence stages."""

from kCuteDSL.core import SmemWorkspace
from kCuteDSL.types import F32, CuteTensorLike

from enjade.execution.scheduler.queues.spec import ConvergenceSpec


class PeakWorkspace(SmemWorkspace[ConvergenceSpec, F32]):
    def __init__(self, spec: ConvergenceSpec, peaks: CuteTensorLike) -> None:
        super().__init__(spec, (peaks,), alignment_bytes=4)
