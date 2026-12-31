"""Rigid layout and vertex transition phase."""

from dataclasses import dataclass

from kCuteDSL.core import KernelSpec


@dataclass(frozen=True)
class BodyUpdateSpec(KernelSpec):
    with_bodies: int
    phase: int

    def validate(self) -> None:
        assert self.with_bodies in (0, 1, 12) and self.phase in (0, 2)
