"""Frozen contact-publication specialization combinations."""

from dataclasses import dataclass

from kCuteDSL.core import KernelSpec


@dataclass(frozen=True)
class PublishSpec(KernelSpec):
    analytic: bool
    cloth_fb: bool

    def validate(self) -> None:
        assert type(self.analytic) is bool and type(self.cloth_fb) is bool
        assert (self.analytic, self.cloth_fb) in (
            (False, False),
            (True, False),
            (False, True),
        )


@dataclass(frozen=True)
class RoundPublishSpec(KernelSpec):
    analytic: bool

    def validate(self) -> None:
        assert self.analytic is True
