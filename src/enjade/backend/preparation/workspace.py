"""Read keys only after every lane has populated shared memory."""

from kCuteDSL.core import SmemWorkspace
from kCuteDSL.types import I32, I64, U32, CuteTensorLike

from enjade.backend.preparation.spec import OrderSpec, ScanSpec


class KeyWorkspace(SmemWorkspace[OrderSpec, U32 | I64]):
    def __init__(self, spec: OrderSpec, keys: CuteTensorLike) -> None:
        super().__init__(spec, (keys,), alignment_bytes=spec.bits // 8)


class SumWorkspace(SmemWorkspace[ScanSpec, I32]):
    def __init__(self, spec: ScanSpec, totals: CuteTensorLike) -> None:
        super().__init__(spec, (totals,), alignment_bytes=4)
