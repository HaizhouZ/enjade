"""The terminal mesh queue has two counters, one per feature kind."""

from dataclasses import dataclass

from kCuteDSL.core import KernelSpec


@dataclass(frozen=True)
class PairSpec(KernelSpec):
    kind: int
    analytic: bool
    terminal: bool

    def validate(self) -> None:
        assert (
            type(self.kind) is int
            and type(self.analytic) is bool
            and type(self.terminal) is bool
        )
        assert (self.kind, self.analytic, self.terminal) in (
            (0, False, False),
            (1, False, False),
            (0, True, False),
            (0, False, True),
            (1, False, True),
        )
