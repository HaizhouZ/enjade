"""Key storage and CTA width for the merge and prefix scan stages."""

from dataclasses import dataclass

from kCuteDSL.core import KernelSpec


@dataclass(frozen=True)
class OrderSpec(KernelSpec):
    bits: int

    def validate(self) -> None:
        assert self.bits in (32, 64)


@dataclass(frozen=True)
class ScanSpec(KernelSpec):
    lanes: int = 128

    def validate(self) -> None:
        assert self.lanes == 128
