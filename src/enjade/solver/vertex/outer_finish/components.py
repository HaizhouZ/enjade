"""Read-only plane geometry borrowed from mutable packed scalars."""

from kCuteDSL.core import GMemRead, KernelComponent
from kCuteDSL.types import F32, CuteTensorLike

from enjade.solver.vertex.outer_finish.spec import OuterFinishSpec


class PlaneScalars(KernelComponent[OuterFinishSpec]):
    def __init__(self, spec: OuterFinishSpec, values: CuteTensorLike) -> None:
        view: GMemRead[F32] = GMemRead(values, alignment_bytes=4)
        super().__init__(spec, view)
        self.view = view
