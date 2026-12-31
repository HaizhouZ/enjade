from __future__ import annotations

from kCuteDSL.core import (
    SmemWorkspace,
)
from kCuteDSL.types import F32, CuteTensorLike

from enjade.execution.scheduler.broadphase.spec import (
    TileSpec,
)


class ChangeWorkspace(SmemWorkspace[TileSpec, F32]):
    def __init__(self, spec: TileSpec, partial: CuteTensorLike) -> None:
        super().__init__(spec, (partial,), alignment_bytes=4)
