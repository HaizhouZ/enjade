"""Supported prediction tile and rigid-body layouts."""

from dataclasses import dataclass

from kCuteDSL.core import KernelSpec


@dataclass(frozen=True)
class PredictSpec(KernelSpec):
    tile: int
    with_bodies: int

    def validate(self) -> None:
        assert self.tile == 256 and self.with_bodies in (0, 1, 12)
