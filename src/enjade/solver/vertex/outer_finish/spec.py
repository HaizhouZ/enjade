"""Analytic-shape specialization for outer completion."""

from dataclasses import dataclass

from kCuteDSL.core import KernelSpec


@dataclass(frozen=True)
class OuterFinishSpec(KernelSpec):
    analytic: bool

    def validate(self) -> None:
        assert type(self.analytic) is bool
