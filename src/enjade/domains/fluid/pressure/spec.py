"""Static specialization constraints for domains.fluid.pressure."""

from dataclasses import dataclass

from kCuteDSL.core import KernelSpec


@dataclass(frozen=True)
class PressureSpec(KernelSpec):
    poly: bool
    warm_start: bool

    def validate(self) -> None:
        assert type(self.poly) is bool and type(self.warm_start) is bool
        assert (self.poly, self.warm_start) in (
            (False, False),
            (False, True),
            (True, False),
            (True, True),
        )
