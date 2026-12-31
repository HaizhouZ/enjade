"""Offer specialization for point-only and resident cached paths."""

from dataclasses import dataclass

from kCuteDSL.core import KernelSpec

BLOCK_THREADS = 1024


@dataclass(frozen=True)
class OfferSpec(KernelSpec):
    points_only: bool
    cached: bool

    def validate(self) -> None:
        assert type(self.points_only) is bool and type(self.cached) is bool
        assert not (self.points_only and self.cached)
