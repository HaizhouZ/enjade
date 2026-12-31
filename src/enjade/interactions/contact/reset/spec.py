"""Fixed grid-stride reset geometry."""

from dataclasses import dataclass

from kCuteDSL.core import KernelSpec


@dataclass(frozen=True)
class ResetSpec(KernelSpec):
    threads: int = 128

    def validate(self) -> None:
        assert self.threads == 128
