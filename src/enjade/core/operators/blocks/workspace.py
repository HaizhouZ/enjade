"""Warp-shared intermediate for the two affine basis changes."""

from kCuteDSL.core import SmemWorkspace
from kCuteDSL.types import F32, CuteTensorLike

from enjade.core.operators.blocks.spec import CrossSpec


class CrossWorkspace(SmemWorkspace[CrossSpec, F32]):
    def __init__(self, spec: CrossSpec, work: CuteTensorLike) -> None:
        super().__init__(spec, (work,), alignment_bytes=4)
