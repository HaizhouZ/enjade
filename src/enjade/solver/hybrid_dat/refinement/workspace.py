"""Sixteen warp totals exchanged between strips of the owner prefix scan."""

from kCuteDSL.core import SmemWorkspace
from kCuteDSL.types import I32, CuteTensorLike

from enjade.solver.hybrid_dat.refinement.spec import PrefixSpec


class StripWorkspace(SmemWorkspace[PrefixSpec, I32]):
    def __init__(self, spec: PrefixSpec, totals: CuteTensorLike) -> None:
        super().__init__(spec, (totals,), alignment_bytes=4)
