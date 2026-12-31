"""Supported per-block joint commit widths."""

from dataclasses import dataclass

from kCuteDSL.core import KernelSpec


@dataclass(frozen=True)
class CommitSpec(KernelSpec):
    width: int = 128

    def validate(self) -> None:
        assert self.width in (128, 256, 512, 1024)
