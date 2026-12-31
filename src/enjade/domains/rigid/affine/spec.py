"""Affine operator specialization."""

from dataclasses import dataclass

from kCuteDSL.core import KernelSpec


@dataclass(frozen=True)
class AffineSpec(KernelSpec):
    threads: int = 32

    def validate(self) -> None:
        assert self.threads == 32


@dataclass(frozen=True)
class StateSpec(KernelSpec):
    mode: int

    def validate(self) -> None:
        assert type(self.mode) is int and self.mode in (1, 2, 3, 4)
