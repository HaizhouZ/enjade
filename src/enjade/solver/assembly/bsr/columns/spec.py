"""Four independent BSR rows per 128-thread block."""

from dataclasses import dataclass

from kCuteDSL.core import KernelSpec


@dataclass(frozen=True)
class ColumnsSpec(KernelSpec):
    threads: int = 128

    def validate(self) -> None:
        assert self.threads == 128
