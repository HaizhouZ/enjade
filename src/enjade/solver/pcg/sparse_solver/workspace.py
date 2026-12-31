"""Scoped per-phase scratch used by sparse PCG partitions."""

from kCuteDSL.core import SmemWorkspace
from kCuteDSL.types import F32, I32, CuteTensorLike

from enjade.solver.pcg.sparse_solver.spec import PcgSpec


class PcgFloatWorkspace(SmemWorkspace[PcgSpec, F32]):
    def __init__(self, spec: PcgSpec, buffer: CuteTensorLike) -> None:
        super().__init__(spec, (buffer,), alignment_bytes=4)


class PcgIndexWorkspace(SmemWorkspace[PcgSpec, I32]):
    def __init__(self, spec: PcgSpec, buffer: CuteTensorLike) -> None:
        super().__init__(spec, (buffer,), alignment_bytes=4)
