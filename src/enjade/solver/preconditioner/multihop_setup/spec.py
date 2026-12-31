"""Supported sparse approximate inverse widths and search modes."""

from dataclasses import dataclass

from kCuteDSL.core import KernelSpec


@dataclass(frozen=True)
class MultihopSetupSpec(KernelSpec):
    width: int
    packed: bool
    three: bool

    def validate(self) -> None:
        assert (self.width, self.packed, self.three) in (
            (7, False, False),
            (7, False, True),
            (7, True, True),
            (10, False, False),
            (10, False, True),
        )
