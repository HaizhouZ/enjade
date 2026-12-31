"""Phase-field operation."""

from dataclasses import dataclass

from kCuteDSL.core import KernelSpec


@dataclass(frozen=True)
class PhaseSpec(KernelSpec):
    stage: str

    def validate(self) -> None:
        assert self.stage in ("smooth_phase", "curvature", "tension")
