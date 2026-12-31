"""Wall-grid operation."""

from dataclasses import dataclass

from kCuteDSL.core import KernelSpec


@dataclass(frozen=True)
class WallSpec(KernelSpec):
    stage: str

    def validate(self) -> None:
        assert self.stage in (
            "normalize",
            "project",
            "diffuse",
            "apply_velocity",
            "normals",
        )
