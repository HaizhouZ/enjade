"""Compile-time direction and mask format of the episode state transfer."""

from dataclasses import dataclass

from kCuteDSL.core import KernelSpec


@dataclass(frozen=True)
class SegmentSpec(KernelSpec):
    save: bool = False
    byte_mask: bool = False
    threads: int = 128

    def validate(self) -> None:
        assert not (self.save and self.byte_mask)
        assert 0 < self.threads <= 1024 and self.threads % 32 == 0
