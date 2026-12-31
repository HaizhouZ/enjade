"""Joint specializations for affine bulk assembly."""

from dataclasses import dataclass

from kCuteDSL.core import KernelSpec


@dataclass(frozen=True)
class AffineSpec(KernelSpec):
    has_joints: bool

    def validate(self) -> None:
        assert type(self.has_joints) is bool
