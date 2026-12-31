"""Scoped ownership of one dynamic shared chord buffer."""

from kCuteDSL.core import SmemWorkspace
from kCuteDSL.types import F32, CuteTensorLike

from enjade.domains.mpm.mpm_chords.spec import LocalSpec


class ChordWorkspace(SmemWorkspace[LocalSpec, F32]):
    def __init__(self, spec: LocalSpec, values: CuteTensorLike) -> None:
        super().__init__(spec, (values,), alignment_bytes=4)
