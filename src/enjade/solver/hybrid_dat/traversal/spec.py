"""Only VT lifts a moving endpoint. EE uses the refitted leaf bounds."""

from dataclasses import dataclass

from kCuteDSL.core import KernelSpec


@dataclass(frozen=True)
class QuerySpec(KernelSpec):
    kind: int
    curved: bool
    analytic: bool
    body_box: bool

    def validate(self) -> None:
        assert (
            type(self.kind) is int
            and type(self.curved) is bool
            and type(self.analytic) is bool
            and type(self.body_box) is bool
        )
        assert (self.kind, self.curved, self.analytic, self.body_box) in (
            (0, False, False, False),
            (0, True, False, False),
            (0, True, True, False),
            (1, False, False, False),
            (0, True, False, True),
        )
