"""Thread geometry for per-world contact owner kernels."""

from dataclasses import dataclass

from kCuteDSL.core import KernelSpec


@dataclass(frozen=True)
class OwnerSpec(KernelSpec):
    threads: int = 128

    def validate(self) -> None:
        assert self.threads == 128
