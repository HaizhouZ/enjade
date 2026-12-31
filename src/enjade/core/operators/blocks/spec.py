"""One cross block per affine joint."""

from dataclasses import dataclass

from kCuteDSL.core import KernelSpec


@dataclass(frozen=True)
class CrossSpec(KernelSpec):
    dofs: int = 12

    def validate(self) -> None:
        assert self.dofs == 12


@dataclass(frozen=True)
class RetirementSpec(KernelSpec):
    """Contact retirement visits 128 rows per block stride."""

    threads: int = 128

    def validate(self) -> None:
        assert self.threads == 128


@dataclass(frozen=True)
class FactorSpec(KernelSpec):
    """The surface factor format has 32 field planes."""

    fields: int = 32

    def validate(self) -> None:
        assert self.fields == 32
