"""Analytic shapes always include curved motion."""

from dataclasses import dataclass

from kCuteDSL.core import KernelSpec


@dataclass(frozen=True)
class GuardSpec(KernelSpec):
    curved: bool
    analytic: bool

    def validate(self) -> None:
        assert type(self.curved) is bool and type(self.analytic) is bool
        assert self.curved or not self.analytic


@dataclass(frozen=True)
class PublishSpec(KernelSpec):
    threads: int = 128

    def validate(self) -> None:
        assert self.threads == 128
