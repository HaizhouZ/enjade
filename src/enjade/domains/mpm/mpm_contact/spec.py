"""Rigid body width for contact assembly."""

from dataclasses import dataclass

from kCuteDSL.core import KernelSpec


@dataclass(frozen=True)
class ContactSpec(KernelSpec):
    width: int

    def validate(self) -> None:
        assert type(self.width) is int and self.width in (6, 12)
