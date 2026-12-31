"""The vertex health scan uses 256 threads per block."""

from dataclasses import dataclass

from kCuteDSL.core import KernelSpec


@dataclass(frozen=True)
class HealthSpec(KernelSpec):
    tile: int = 256

    def validate(self) -> None:
        assert self.tile == 256
