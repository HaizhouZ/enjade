"""Supported vertex completion variants."""

from dataclasses import dataclass

from kCuteDSL.core import KernelSpec


@dataclass(frozen=True)
class CompleteSpec(KernelSpec):
    prediction: bool
    tile: int
    analytic: bool
    with_bodies: int
    cloth_fb: bool

    def validate(self) -> None:
        assert (
            self.prediction,
            self.tile,
            self.analytic,
            self.with_bodies,
            self.cloth_fb,
        ) in (
            (False, 128, False, 0, False),
            (False, 128, False, 1, False),
            (False, 128, False, 12, False),
            (False, 128, True, 1, False),
            (False, 128, True, 12, False),
            (False, 128, False, 12, True),
            (True, 128, False, 0, False),
            (True, 128, True, 0, False),
            (True, 128, False, 0, True),
        )
