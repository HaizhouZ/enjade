"""One block's candidate totals, quadrature errors or selected step."""

from kCuteDSL.core import SmemWorkspace
from kCuteDSL.types import F32, F64, CuteTensorLike

from enjade.solver.linesearch.finish_search.spec import FinishSpec


class ScoreWorkspace(SmemWorkspace[FinishSpec, F32 | F64]):
    def __init__(
        self, spec: FinishSpec, scratch: CuteTensorLike, alignment: int
    ) -> None:
        super().__init__(spec, (scratch,), alignment_bytes=alignment)
