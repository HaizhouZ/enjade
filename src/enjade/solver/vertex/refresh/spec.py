"""Cached and uncached analytic-contact refresh."""

from dataclasses import dataclass

from kCuteDSL.core import KernelSpec


@dataclass(frozen=True)
class RefreshSpec(KernelSpec):
    cached: bool

    def validate(self) -> None:
        assert type(self.cached) is bool
