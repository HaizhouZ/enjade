"""An immutable snapshot of 1024 vertex dependency bits per block."""

from kCuteDSL.core import SmemWorkspace
from kCuteDSL.types import I32, CuteTensorLike

from enjade.solver.hybrid_dat.pages.spec import PageSpec


class DependencyMaskWorkspace(SmemWorkspace[PageSpec, I32]):
    def __init__(self, spec: PageSpec, words: CuteTensorLike) -> None:
        super().__init__(spec, (words,), alignment_bytes=4)
