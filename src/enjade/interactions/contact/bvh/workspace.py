"""Bounds reduction scratch shared by BVH partitioning and Morton encoding."""

from kCuteDSL.core import SmemWorkspace
from kCuteDSL.types import F32, CuteTensorLike

from enjade.interactions.contact.bvh.spec import TreeSpec


class BoundsWorkspace(SmemWorkspace[TreeSpec, F32]):
    def __init__(self, spec: TreeSpec, bounds: CuteTensorLike) -> None:
        super().__init__(spec, (bounds,), alignment_bytes=4)
