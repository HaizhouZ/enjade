"""Component scratch capacities for row admission."""

from dataclasses import dataclass

from kCuteDSL.core import KernelSpec

COMPONENT_WIDTHS = (1024, 4096, 6144, 11264, 0)


@dataclass(frozen=True)
class SelectionSpec(KernelSpec):
    width: int

    def validate(self) -> None:
        assert self.width in COMPONENT_WIDTHS
