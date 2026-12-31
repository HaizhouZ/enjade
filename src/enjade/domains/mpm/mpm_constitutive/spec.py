"""Static specialization constraints for domains.mpm.mpm_constitutive."""

from dataclasses import dataclass

from kCuteDSL.core import KernelSpec


@dataclass(frozen=True)
class StableReturnSpec(KernelSpec):
    prepare: bool

    def validate(self) -> None:
        assert type(self.prepare) is bool
        assert (self.prepare,) in ((True,), (False,))
