"""Per-warp live-plane counts for the outer completion reduction."""

from kCuteDSL.core import SmemWorkspace
from kCuteDSL.types import I32, CuteTensorLike

from enjade.solver.vertex.outer_finish.spec import OuterFinishSpec


class PlaneCountWorkspace(SmemWorkspace[OuterFinishSpec, I32]):
    def __init__(self, spec: OuterFinishSpec, values: CuteTensorLike) -> None:
        super().__init__(spec, (values,), alignment_bytes=4)
