"""Six diagonal intervals per query, shared by all lanes of the traversal."""

from kCuteDSL.core import SmemWorkspace
from kCuteDSL.types import F32, CuteTensorLike

from enjade.solver.hybrid_dat.traversal.spec import QuerySpec


class ProjectionWorkspace(SmemWorkspace[QuerySpec, F32]):
    def __init__(self, spec: QuerySpec, projection: CuteTensorLike) -> None:
        super().__init__(spec, (projection,), alignment_bytes=4)
