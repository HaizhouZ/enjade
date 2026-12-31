"""Block geometry of the binary BVH builder and the query plan."""

from dataclasses import dataclass

from kCuteDSL.core import KernelSpec


@dataclass(frozen=True)
class TreeSpec(KernelSpec):
    threads: int = 128

    def validate(self) -> None:
        assert self.threads == 128


@dataclass(frozen=True)
class QuerySpec(KernelSpec):
    kind: int

    def validate(self) -> None:
        assert self.kind in (0, 1)
