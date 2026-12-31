"""Shared histogram prefix buffer."""

from kCuteDSL.core import SmemWorkspace
from kCuteDSL.types import I32, CuteTensorLike

from enjade.domains.fluid.transport_base.spec import BaseSpec


class PrefixWorkspace(SmemWorkspace[BaseSpec, I32]):
    def __init__(self, spec: BaseSpec, values: CuteTensorLike) -> None:
        super().__init__(spec, (values,), alignment_bytes=4)
