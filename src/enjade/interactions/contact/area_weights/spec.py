"""Fixed grid-stride contact weighting geometry."""

from dataclasses import dataclass

from kCuteDSL.core import KernelSpec


@dataclass(frozen=True)
class AreaSpec(KernelSpec):
    threads: int = 128

    def validate(self) -> None:
        assert self.threads == 128
