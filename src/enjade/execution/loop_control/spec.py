"""One control lane per graph, one four-warp block for status aggregation."""

from dataclasses import dataclass

from kCuteDSL.core import KernelSpec


@dataclass(frozen=True)
class ControlSpec(KernelSpec):
    threads: int = 1

    def validate(self) -> None:
        assert self.threads == 1


@dataclass(frozen=True)
class LatchSpec(KernelSpec):
    threads: int = 128

    def validate(self) -> None:
        assert self.threads == 128
