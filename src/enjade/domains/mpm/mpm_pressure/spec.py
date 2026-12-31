"""Pressure worker layout."""

from dataclasses import dataclass

from kCuteDSL.core import KernelSpec


@dataclass(frozen=True)
class PressureSpec(KernelSpec):
    width: int

    def validate(self) -> None:
        assert self.width in (6, 12)
