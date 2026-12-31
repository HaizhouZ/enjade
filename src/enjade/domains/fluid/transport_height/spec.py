"""Height-field stage."""

from dataclasses import dataclass

from kCuteDSL.core import KernelSpec


@dataclass(frozen=True)
class HeightSpec(KernelSpec):
    stage: str

    def validate(self) -> None:
        assert self.stage in ("columns", "surface_height", "hydrostatic")
