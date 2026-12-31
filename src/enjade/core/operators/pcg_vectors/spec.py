"""Valid specialization tuples for resident matrix-free PCG."""

from dataclasses import dataclass

from kCuteDSL.core import KernelSpec


@dataclass(frozen=True)
class ResidentVectorSpec(KernelSpec):
    mpm: bool
    lanes: int
    width: int
    precision: int

    def validate(self) -> None:
        assert (
            type(self.mpm) is bool
            and type(self.lanes) is int
            and type(self.width) is int
            and type(self.precision) is int
        )
        assert (
            self.mpm,
            self.lanes,
            self.width,
            self.precision,
        ) in (
            (True, 0, 6, 0),
            (True, 32, 6, 0),
            (True, 32, 12, 0),
            (True, 32, 6, 32),
            (True, 32, 6, 64),
            (True, 32, 12, 32),
            (True, 32, 12, 64),
            (False, 1, 6, 32),
            (False, 1, 6, 64),
            (False, 1, 12, 32),
            (False, 1, 12, 64),
            (False, 32, 6, 32),
            (False, 32, 6, 64),
            (False, 32, 12, 32),
            (False, 32, 12, 64),
        )
