"""Four warps per multihop sort block."""

from dataclasses import dataclass

from kCuteDSL.core import KernelSpec


@dataclass(frozen=True)
class MultihopSortSpec(KernelSpec):
    threads: int = 128

    def validate(self) -> None:
        assert self.threads == 128
