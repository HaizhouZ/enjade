"""Fixed launch geometry for wide BVH construction."""

from dataclasses import dataclass

from kCuteDSL.core import KernelSpec


@dataclass(frozen=True)
class WideBvhSpec(KernelSpec):
    threads: int = 128

    def validate(self) -> None:
        assert self.threads == 128


SEGMENT_START = 10
SEGMENT_END = 13
SEGMENT_RADIUS = 16
SEGMENT_WIDTH = 17
