"""Shared scratch for ordered endpoint prefix scans."""

from kCuteDSL.core import SmemWorkspace
from kCuteDSL.types import F64, I32, CuteTensorLike

from enjade.solver.hybrid_dat.joint_sources.spec import JointSourceSpec


class EndpointScanWorkspace(SmemWorkspace[JointSourceSpec, I32]):
    def __init__(self, spec: JointSourceSpec, scratch: CuteTensorLike) -> None:
        super().__init__(spec, (scratch,), alignment_bytes=4)


class EndpointValueWorkspace(SmemWorkspace[JointSourceSpec, F64]):
    def __init__(self, spec: JointSourceSpec, scratch: CuteTensorLike) -> None:
        super().__init__(spec, (scratch,), alignment_bytes=8)
