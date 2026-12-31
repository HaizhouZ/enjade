"""Candidate and primitive row specializations."""

from dataclasses import dataclass

from kCuteDSL.core import KernelSpec


@dataclass(frozen=True)
class JointRowsSpec(KernelSpec):
    round_pairs: bool = False

    def validate(self) -> None:
        assert type(self.round_pairs) is bool
