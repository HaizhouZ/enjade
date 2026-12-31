"""Static specialization constraints for domains.mpm.mpm_limits."""

from dataclasses import dataclass

from kCuteDSL.core import KernelSpec


@dataclass(frozen=True)
class LimitsSpec(KernelSpec):
    stage: int

    def validate(self) -> None:
        assert type(self.stage) is int
        assert (self.stage,) in ((0,), (1,), (2,), (3,), (4,))
