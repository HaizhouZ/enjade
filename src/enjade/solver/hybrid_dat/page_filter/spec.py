"""Analytic pages include swept primitives."""

from dataclasses import dataclass

from kCuteDSL.core import KernelSpec


@dataclass(frozen=True)
class FilterSpec(KernelSpec):
    analytic: bool

    def validate(self) -> None:
        assert type(self.analytic) is bool
