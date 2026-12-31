"""Pressure right-hand side launch layout."""

from dataclasses import dataclass

from kCuteDSL.core import KernelSpec


@dataclass(frozen=True)
class RhsSpec(KernelSpec):
    threads: int = 128

    def validate(self) -> None:
        assert self.threads == 128
