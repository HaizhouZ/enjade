"""Specializations for frame-time coordinate export."""

from __future__ import annotations

from dataclasses import dataclass

from kCuteDSL.core import KernelSpec


@dataclass(frozen=True)
class RecordingSpec(KernelSpec):
    dtype: str = "float32"
    threads: int = 128

    def validate(self) -> None:
        assert self.dtype in ("float32", "float64")
        assert 0 < self.threads <= 1024 and self.threads % 32 == 0
