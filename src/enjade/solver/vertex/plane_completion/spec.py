"""Plane completion specializations."""

from dataclasses import dataclass

from kCuteDSL.core import KernelSpec


@dataclass(frozen=True)
class PlaneCompletionSpec(KernelSpec):
    analytic: bool
    cloth_fb: bool = False

    def validate(self) -> None:
        assert type(self.analytic) is bool and type(self.cloth_fb) is bool
