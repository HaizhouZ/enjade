"""Immutable row geometry for packed shape metadata."""

from dataclasses import dataclass

from kCuteDSL.core import KernelSpec


@dataclass(frozen=True)
class ShapeTableSpec(KernelSpec):
    columns: int

    def validate(self) -> None:
        assert self.columns > 0
