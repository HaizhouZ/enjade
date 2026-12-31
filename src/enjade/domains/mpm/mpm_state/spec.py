"""Fixed thread layout for MPM state operators."""

from dataclasses import dataclass

from kCuteDSL.core import KernelSpec


@dataclass(frozen=True)
class StateSpec(KernelSpec):
    threads: int = 128

    def validate(self) -> None:
        assert self.threads in (1, 128)


@dataclass(frozen=True)
class BulkSpec(KernelSpec):
    reinforced: bool

    def validate(self) -> None:
        assert type(self.reinforced) is bool
