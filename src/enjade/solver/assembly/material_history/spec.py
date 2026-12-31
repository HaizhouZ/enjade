"""One material element per lane with 128 threads per block."""

from dataclasses import dataclass

from kCuteDSL.core import KernelSpec


@dataclass(frozen=True)
class MaterialHistorySpec(KernelSpec):
    threads: int = 128

    def validate(self) -> None:
        assert self.threads == 128
