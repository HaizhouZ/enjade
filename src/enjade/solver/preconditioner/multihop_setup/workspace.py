"""Warp-local matrix patches for the factorization phase."""

from kCuteDSL.core import SmemWorkspace
from kCuteDSL.types import F32, CuteTensorLike

from enjade.solver.preconditioner.multihop_setup.spec import MultihopSetupSpec


class PatchWorkspace(SmemWorkspace[MultihopSetupSpec, F32]):
    def __init__(self, spec: MultihopSetupSpec, patch: CuteTensorLike) -> None:
        super().__init__(spec, (patch,), alignment_bytes=4)
