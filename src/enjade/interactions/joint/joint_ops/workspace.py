"""Scratch storage for joint constraint reductions."""

from kCuteDSL.core import SmemWorkspace
from kCuteDSL.types import F32, CuteTensorLike

from enjade.interactions.joint.joint_ops.spec import JointIOStateSpec, JointStateSpec


class JointWorkspace(SmemWorkspace[JointStateSpec | JointIOStateSpec, F32]):
    def __init__(
        self, spec: JointStateSpec | JointIOStateSpec, scratch: CuteTensorLike
    ) -> None:
        super().__init__(spec, (scratch,), alignment_bytes=4)
