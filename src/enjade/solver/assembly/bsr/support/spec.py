"""Supported rigid-body row widths in the BSR support bitmap."""

from dataclasses import dataclass

from kCuteDSL.core import KernelSpec


@dataclass(frozen=True)
class SupportSpec(KernelSpec):
    body_parts: int = 2

    def validate(self) -> None:
        assert self.body_parts in (2, 4)
