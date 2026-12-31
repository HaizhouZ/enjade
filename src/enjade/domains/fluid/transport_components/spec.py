"""Pressure connected-component stage."""

from dataclasses import dataclass

from kCuteDSL.core import KernelSpec


@dataclass(frozen=True)
class ComponentSpec(KernelSpec):
    stage: str

    def validate(self) -> None:
        assert self.stage in ("components", "sum_sealed", "gauge")
