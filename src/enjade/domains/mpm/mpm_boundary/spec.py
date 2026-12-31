"""Field boundary worker layout."""

from dataclasses import dataclass

from kCuteDSL.core import KernelSpec


@dataclass(frozen=True)
class BoundarySpec(KernelSpec):
    threads: int = 128

    def validate(self) -> None:
        assert self.threads == 128
