"""Shared lanes of a rigid body reduction."""

from kCuteDSL.core import SmemWorkspace
from kCuteDSL.types import F32, CuteTensorLike

from enjade.domains.rigid.body.spec import BodyBulkSpec, BodyChunksSpec


class ReductionWorkspace(SmemWorkspace[BodyBulkSpec, F32]):
    def __init__(self, spec: BodyBulkSpec, values: CuteTensorLike) -> None:
        super().__init__(spec, (values,), alignment_bytes=4)


class ChunkWorkspace(SmemWorkspace[BodyChunksSpec, F32]):
    def __init__(self, spec: BodyChunksSpec, values: CuteTensorLike) -> None:
        super().__init__(spec, (values,), alignment_bytes=4)
