"""ST-FLIP coupling operator contract."""

from dataclasses import dataclass

from kCuteDSL.core import KernelSpec


@dataclass(frozen=True)
class CouplingSpec(KernelSpec):
    def validate(self) -> None:
        pass
