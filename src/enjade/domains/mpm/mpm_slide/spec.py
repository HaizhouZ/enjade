"""Static specialization constraints for domains.mpm.mpm_slide."""

from dataclasses import dataclass

from kCuteDSL.core import KernelSpec


@dataclass(frozen=True)
class PatchesSpec(KernelSpec):
    stage: int

    def validate(self) -> None:
        assert type(self.stage) is int
        assert (self.stage,) in ((0,), (1,), (2,), (3,), (4,))


@dataclass(frozen=True)
class SlideSpec(KernelSpec):
    threads: int = 128

    def validate(self) -> None:
        assert self.threads == 128
