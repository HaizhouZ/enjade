"""Fluid grid clear launch layout."""

from dataclasses import dataclass

from kCuteDSL.core import KernelSpec


@dataclass(frozen=True)
class ClearSpec(KernelSpec):
    threads: int = 128

    def validate(self) -> None:
        assert self.threads == 128
