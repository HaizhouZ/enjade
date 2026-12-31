"""Sparse row ordering, body width and element assembly variants."""

from dataclasses import dataclass

from kCuteDSL.core import KernelSpec


@dataclass(frozen=True)
class RowSpec(KernelSpec):
    threads: int = 1024

    def validate(self) -> None:
        assert self.threads in (1024, 128)


@dataclass(frozen=True)
class OrderSpec(KernelSpec):
    indices_only: bool
    body_parts: int

    def validate(self) -> None:
        assert self.body_parts in (2, 4) and (
            not self.indices_only or self.body_parts == 2
        )


@dataclass(frozen=True)
class PrefixSpec(KernelSpec):
    body_parts: int

    def validate(self) -> None:
        assert self.body_parts in (2, 4)


@dataclass(frozen=True)
class BodySpec(KernelSpec):
    body_dofs: int

    def validate(self) -> None:
        assert self.body_dofs in (6, 12)


@dataclass(frozen=True)
class MaterialSpec(KernelSpec):
    tetrahedral: bool
    reinforced: bool

    def validate(self) -> None:
        assert type(self.tetrahedral) is bool and type(self.reinforced) is bool
