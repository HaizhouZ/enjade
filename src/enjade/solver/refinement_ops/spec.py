"""One warp computes each affine body's load."""

from dataclasses import dataclass

from kCuteDSL.core import KernelSpec


@dataclass(frozen=True)
class RefinementSpec(KernelSpec):
    threads: int = 32

    def validate(self) -> None:
        assert self.threads == 32
