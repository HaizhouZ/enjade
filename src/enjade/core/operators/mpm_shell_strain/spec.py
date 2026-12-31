"""Shell or beam strain evaluation and commit."""

from dataclasses import dataclass

from kCuteDSL.core import KernelSpec


@dataclass(frozen=True)
class StrainSpec(KernelSpec):
    commit: int
    rod: bool

    def validate(self) -> None:
        assert (self.commit, self.rod) in (
            (0, False),
            (1, False),
            (2, False),
            (0, True),
            (1, True),
        )
