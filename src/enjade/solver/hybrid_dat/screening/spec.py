from dataclasses import dataclass

from kCuteDSL.core import KernelSpec


@dataclass(frozen=True)
class ScreenSpec(KernelSpec):
    has_corner: bool

    def validate(self) -> None:
        assert isinstance(self.has_corner, bool)


@dataclass(frozen=True)
class EntrySpec(KernelSpec):
    threads: int = 256

    def validate(self) -> None:
        assert self.threads == 256
