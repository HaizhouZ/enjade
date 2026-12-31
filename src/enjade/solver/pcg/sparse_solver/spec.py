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

    factor_slots: int = 0
    factor_width: int = 0
    tiles: int = 0
    large: bool = False

    def validate(self) -> None:
        assert type(self.precondition_width) is int and self.precondition_width in (6, 12)
        assert type(self.factor_slots) is int and type(self.factor_width) is int
        assert type(self.tiles) is int and type(self.large) is bool
        assert self.tiles in (0, *PACKED_COUNTS)
        assert self.factor_width in (0, 7, 10)
        if self.tiles:
            assert not self.large and self.factor_width == 0
        if self.large or not self.factor_width:
            assert self.factor_slots == 0
        elif self.factor_slots == 12:
            assert self.precondition_width == 6 and self.factor_width == 7
        else:
            assert self.factor_slots in (0, 24)
