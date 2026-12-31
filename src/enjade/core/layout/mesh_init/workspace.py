"""One block's scratch space for deterministic pairwise summation."""

from kCuteDSL.core import SmemWorkspace
from kCuteDSL.types import F32, CuteTensorLike

from enjade.core.layout.mesh_init.spec import MeshSpec


class ReductionWorkspace(SmemWorkspace[MeshSpec, F32]):
    def __init__(self, spec: MeshSpec, stages: tuple[CuteTensorLike, ...]) -> None:
        super().__init__(spec, stages, alignment_bytes=4)
