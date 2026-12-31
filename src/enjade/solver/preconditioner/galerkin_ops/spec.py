"""128-thread launch geometry for the Galerkin operators."""

from dataclasses import dataclass

from kCuteDSL.core import KernelSpec


@dataclass(frozen=True)
class GalerkinSpec(KernelSpec):
    threads: int = 128

    def validate(self) -> None:
        assert self.threads == 128
