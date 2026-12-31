"""Exact rigid-body contact-evaluation variants."""

from dataclasses import dataclass

from kCuteDSL.core import KernelSpec


@dataclass(frozen=True)
class EvaluationSpec(KernelSpec):
    dofs: int
    analytic: bool

    def validate(self) -> None:
        assert type(self.dofs) is int and type(self.analytic) is bool
        assert (self.dofs, self.analytic) in (
            (0, False),
            (6, False),
            (6, True),
            (12, False),
            (12, True),
        )
