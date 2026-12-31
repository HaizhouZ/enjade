"""Scoped per-phase scratch used by sparse PCG partitions."""

from kCuteDSL.core import SmemWorkspace
from kCuteDSL.types import F32, I32, CuteTensorLike

from enjade.solver.pcg.sparse_solver.spec import (
    AdaptiveHopLargeSpec,
    MultihopSpec,
    PackedSpec,
    PcgSpec,
)


class PcgFloatWorkspace(
    SmemWorkspace[PcgSpec | MultihopSpec | AdaptiveHopLargeSpec | PackedSpec, F32]
):
    def __init__(
        self,
        spec: PcgSpec | MultihopSpec | AdaptiveHopLargeSpec | PackedSpec,
        buffer: CuteTensorLike,
    ) -> None:
        super().__init__(spec, (buffer,), alignment_bytes=4)


class PcgIndexWorkspace(
    SmemWorkspace[PcgSpec | MultihopSpec | AdaptiveHopLargeSpec | PackedSpec, I32]
):
    def __init__(
        self,
        spec: PcgSpec | MultihopSpec | AdaptiveHopLargeSpec | PackedSpec,
        buffer: CuteTensorLike,
    ) -> None:
        super().__init__(spec, (buffer,), alignment_bytes=4)
