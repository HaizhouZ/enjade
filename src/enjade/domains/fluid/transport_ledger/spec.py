"""Ledger stage specialization."""

from dataclasses import dataclass

from kCuteDSL.core import KernelSpec


@dataclass(frozen=True)
class LedgerSpec(KernelSpec):
    stage: str

    def validate(self) -> None:
        assert self.stage in ("particles_state", "grid_state")
