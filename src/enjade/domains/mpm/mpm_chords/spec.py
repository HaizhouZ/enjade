"""Local solver stage."""

from dataclasses import dataclass

from kCuteDSL.core import KernelSpec


@dataclass(frozen=True)
class LocalSpec(KernelSpec):
    stage: int

    def validate(self) -> None:
        assert self.stage in range(12)
