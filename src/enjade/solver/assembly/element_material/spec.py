"""Material law specialization."""

from dataclasses import dataclass

from kCuteDSL.core import KernelSpec


@dataclass(frozen=True)
class ElementMaterialSpec(KernelSpec):
    reinforced: bool

    def validate(self) -> None:
        assert type(self.reinforced) is bool
