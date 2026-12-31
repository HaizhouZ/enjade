"""Elastic energy dimensions for membrane and volume elements."""

from __future__ import annotations

from dataclasses import dataclass

from kCuteDSL.core import KernelSpec


@dataclass(frozen=True)
class ElasticitySpec(KernelSpec):
    dimension: int = 3
    threads: int = 128

    def validate(self) -> None:
        assert self.dimension in (2, 3)
        assert 0 < self.threads <= 1024 and self.threads % 32 == 0
