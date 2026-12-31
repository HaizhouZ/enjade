"""Hardware geometry of the per-world refinement passes."""

from dataclasses import dataclass

from cutlass.cute import Int32
from kCuteDSL.contracts import ContractBase
from kCuteDSL.core import KernelSpec

from enjade.backend.math.spec import LocalTensor


@dataclass(frozen=True)
class HeaderSpec(KernelSpec):
    threads: int = 1

    def validate(self) -> None:
        assert self.threads == 1


@dataclass(frozen=True)
class PrefixSpec(KernelSpec):
    threads: int = 512

    def validate(self) -> None:
        assert self.threads == 512


@dataclass(frozen=True)
class DATPairData(ContractBase):
    kind: Int32 | int
    coefficients: LocalTensor
    gaps: LocalTensor
    owners: LocalTensor
    ids: LocalTensor | None = None
    geometry: LocalTensor | None = None


@dataclass(frozen=True)
class PlaneSpec(KernelSpec):
    analytic: bool

    def validate(self) -> None:
        assert type(self.analytic) is bool
