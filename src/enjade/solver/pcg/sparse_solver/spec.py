"""Static specialization constraints for solver.pcg.pcg."""

from dataclasses import dataclass

from kCuteDSL.core import KernelSpec

PARTITION_THREADS = 288

# Identical to the partition and packed layout used by MeshBudget.
LOCAL_WORDS = 448
PACKED_WORDS = LOCAL_WORDS + 16 + PARTITION_THREADS
PACKED_COUNTS = (2, 3)


@dataclass(frozen=True)
class PcgSpec(KernelSpec):
    precondition_width: int

    def validate(self) -> None:
        assert type(self.precondition_width) is int
        assert (self.precondition_width,) in ((6,), (12,))


@dataclass(frozen=True)
class MultihopSpec(KernelSpec):
    precondition_width: int
    factor_slots: int
    factor_width: int

    def validate(self) -> None:
        assert (
            type(self.precondition_width) is int
            and type(self.factor_slots) is int
            and type(self.factor_width) is int
        )
        assert (
            self.precondition_width,
            self.factor_slots,
            self.factor_width,
        ) in (
            (6, 0, 7),
            (6, 0, 10),
            (6, 24, 7),
            (6, 24, 10),
            (12, 0, 7),
            (12, 0, 10),
            (12, 24, 7),
            (12, 24, 10),
            (6, 12, 7),
        )


@dataclass(frozen=True)
class AdaptiveHopLargeSpec(KernelSpec):
    precondition_width: int
    factor_slots: int
    factor_width: int

    def validate(self) -> None:
        assert (
            type(self.precondition_width) is int
            and type(self.factor_slots) is int
            and type(self.factor_width) is int
        )
        assert (
            self.precondition_width,
            self.factor_slots,
            self.factor_width,
        ) in ((6, 0, 7), (6, 0, 10), (12, 0, 7), (12, 0, 10))


@dataclass(frozen=True)
class PackedSpec(KernelSpec):
    precondition_width: int
    tiles: int

    def validate(self) -> None:
        assert type(self.precondition_width) is int and type(self.tiles) is int
        assert (
            self.precondition_width,
            self.tiles,
        ) in ((6, 2), (6, 3), (12, 2), (12, 3))
