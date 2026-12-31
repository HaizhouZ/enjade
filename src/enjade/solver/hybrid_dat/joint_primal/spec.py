"""Static primal propagation configuration."""

from dataclasses import dataclass

from kCuteDSL.core import KernelSpec


@dataclass(frozen=True)
class PrimalSpec(KernelSpec):
    """A single 1024-thread block solves the body basis."""

    def validate(self) -> None:
        pass
