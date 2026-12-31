"""Per-block affine assembly and factorization storage."""

from kCuteDSL.core import SmemWorkspace
from kCuteDSL.types import F32, CuteTensorLike

from enjade.solver.assembly.affine_system.spec import AffineSpec


class AffineWorkspace(SmemWorkspace[AffineSpec, F32]):
    def __init__(self, spec: AffineSpec, values: CuteTensorLike) -> None:
        super().__init__(spec, (values,), alignment_bytes=4)
