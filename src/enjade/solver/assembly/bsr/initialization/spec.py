"""Fixed thread geometry for BSR initialization."""

from dataclasses import dataclass

from kCuteDSL.core import KernelSpec


@dataclass(frozen=True)
class InitializationSpec(KernelSpec):
    threads: int = 128

    def validate(self) -> None:
        assert self.threads == 128


@dataclass(frozen=True)
class ResetSpec(KernelSpec):
    """Whether bitmap restoration is suppressed for this reset."""

    indices_only: bool = False

    def validate(self) -> None:
        assert isinstance(self.indices_only, bool)
