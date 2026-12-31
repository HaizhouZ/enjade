"""One block per primitive checks all later round primitives."""

from dataclasses import dataclass

from kCuteDSL.core import KernelSpec


@dataclass(frozen=True)
class OverlapSpec(KernelSpec):
    threads: int = 128

    def validate(self) -> None:
        assert self.threads == 128
