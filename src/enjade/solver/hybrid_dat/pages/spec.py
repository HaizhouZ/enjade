"""Four warps commit and scatter. Eight warps reclaim and reserve pages."""

from dataclasses import dataclass

from kCuteDSL.core import KernelSpec


@dataclass(frozen=True)
class PageSpec(KernelSpec):
    threads: int

    def validate(self) -> None:
        assert self.threads in (128, 256)
