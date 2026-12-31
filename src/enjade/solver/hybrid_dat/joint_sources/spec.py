"""Hybrid DAT joint-source specialization."""

from dataclasses import dataclass

from kCuteDSL.core import KernelSpec


@dataclass(frozen=True)
class JointSourceSpec(KernelSpec):
    def validate(self) -> None:
        pass
