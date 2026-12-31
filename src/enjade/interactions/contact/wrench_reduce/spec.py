"""One warp reduces each requested body."""

from dataclasses import dataclass

from kCuteDSL.core import KernelSpec


@dataclass(frozen=True)
class WrenchSpec(KernelSpec):
    threads: int = 32

    def validate(self) -> None:
        assert self.threads == 32
