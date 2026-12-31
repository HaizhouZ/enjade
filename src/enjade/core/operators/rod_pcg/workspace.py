"""Block-local ping-pong buffers for short rod solves."""

from kCuteDSL.core import SmemWorkspace
from kCuteDSL.types import F32, F64, CuteTensorLike

from enjade.core.operators.pcg_vectors.spec import ResidentVectorSpec


class RodScratchWorkspace(SmemWorkspace[ResidentVectorSpec, F32 | F64]):
    def __init__(self, spec: ResidentVectorSpec, buffer: CuteTensorLike) -> None:
        super().__init__(
            spec, (buffer,), alignment_bytes=8 if spec.precision == 64 else 4
        )
