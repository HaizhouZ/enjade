"""Plane preparation uses one lane for each world and 128 for counts."""

from dataclasses import dataclass

from kCuteDSL.core import KernelSpec


@dataclass(frozen=True)
class LocalInitSpec(KernelSpec):
    plane_threads: int = 1
    count_threads: int = 128

    def validate(self) -> None:
        assert self.plane_threads == 1 and self.count_threads == 128
