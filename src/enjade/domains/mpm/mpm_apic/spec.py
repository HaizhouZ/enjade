"""Transfer stage and material specializations."""

from dataclasses import dataclass

from kCuteDSL.core import KernelSpec


@dataclass(frozen=True)
class TransferSpec(KernelSpec):
    stage: int
    pressure: bool
    layered: bool

    def validate(self) -> None:
        assert (self.stage, self.pressure, self.layered) in VARIANTS


VARIANTS = (
    tuple((i, False, False) for i in range(11))
    + tuple((i, True, layer) for i in (2, 6, 10) for layer in (True, False))
    + tuple((i, False, True) for i in (0, 1, 2, 6, 7, 8, 9, 10, 11))
)
