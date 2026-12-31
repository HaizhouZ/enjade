"""Supported point transition phases."""

from dataclasses import dataclass

from kCuteDSL.core import KernelSpec


@dataclass(frozen=True)
class PointStateSpec(KernelSpec):
    mode: int
    tile: int

    def validate(self) -> None:
        assert self.mode in (1, 5, 2, 3, 4) and self.tile == 128
