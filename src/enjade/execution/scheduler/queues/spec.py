"""The allocator scans four warps and the reduction combines eight warp peaks."""

from dataclasses import dataclass

from kCuteDSL.core import KernelSpec


@dataclass(frozen=True)
class QueueSpec(KernelSpec):
    threads: int = 128

    def validate(self) -> None:
        assert self.threads == 128


@dataclass(frozen=True)
class ConvergenceSpec(KernelSpec):
    threads: int = 256

    def validate(self) -> None:
        assert self.threads == 256
