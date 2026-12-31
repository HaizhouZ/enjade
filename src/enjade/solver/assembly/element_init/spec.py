"""Launch geometry for compact assembly preparation."""

from dataclasses import dataclass

from kCuteDSL.core import KernelSpec


@dataclass(frozen=True)
class ElementInitSpec(KernelSpec):
    threads: int = 128

    def validate(self) -> None:
        assert self.threads == 128
