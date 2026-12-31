"""EE uses mesh endpoints only. VT admits the available shape tables."""

from dataclasses import dataclass

from cutlass.cute import Integer
from kCuteDSL.contracts import ContractBase
from kCuteDSL.core import KernelSpec


@dataclass(frozen=True)
class ScanSpec(KernelSpec):
    kind: int
    analytic: bool
    mesh_support: bool
    extended: bool

    def validate(self) -> None:
        assert (
            type(self.kind) is int
            and type(self.analytic) is bool
            and type(self.mesh_support) is bool
            and type(self.extended) is bool
        )
        assert (self.kind, self.analytic, self.mesh_support, self.extended) in (
            (0, False, False, False),
            (1, False, False, False),
            (0, True, False, False),
            (0, True, True, False),
            (0, True, False, True),
            (0, True, True, True),
        )


@dataclass(frozen=True)
class ScanExtents(ContractBase):
    vertices: int | Integer
    owners: int | Integer
    capacity: int | Integer
    bodies: int | Integer
    width: int | Integer
    motion_width: int | Integer
