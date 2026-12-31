"""Numeric assembly specializations."""

from dataclasses import dataclass

from kCuteDSL.core import KernelSpec


@dataclass(frozen=True)
class NumericSpec(KernelSpec):
    width: int
    reinforced: bool

    def validate(self) -> None:
        assert type(self.width) is int and type(self.reinforced) is bool
        assert (
            self.width,
            self.reinforced,
        ) in ((6, False), (6, True), (12, False), (12, True))
