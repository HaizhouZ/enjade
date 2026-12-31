"""Grid assembly stage and layered stencil specialization."""

from dataclasses import dataclass

from kCuteDSL.core import KernelSpec


@dataclass(frozen=True)
class GridAssemblySpec(KernelSpec):
    stage: int
    layered: bool

    def validate(self) -> None:
        assert self.stage in range(10)
        assert not self.layered or self.stage == 0
