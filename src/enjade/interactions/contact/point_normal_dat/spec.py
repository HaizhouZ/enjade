"""Launch geometry for the normal DAT projection."""

from dataclasses import dataclass

from kCuteDSL.core import KernelSpec


@dataclass(frozen=True)
class PointDatSpec(KernelSpec):
    threads: int = 128

    def validate(self) -> None:
        assert self.threads == 128
